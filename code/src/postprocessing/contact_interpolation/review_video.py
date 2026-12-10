#!/usr/bin/env python
"""Side-by-side review video of one whole block: held original | interpolated | RGB.

Each video frame shows one sampled row of the block, three panels wide:

* **held original** - the contacts of the last Kinect frame at or before the
  row, held until the next one: what the data looks like without interpolation
  (a staircase);
* **interpolated** - the ``contact_points_interpolated`` cell of the row: the
  anchor cell itself on an anchor row, the morphed contacts inside an
  interpolated gap, nothing inside a gap left unfilled;
* **Kinect RGB** (optional) - the colour frame of that same Kinect frame.

A header strip carries the caller's block line, the label of the current touch
(or "no touch" between touches), the row's time, the Kinect frame index, a
MEASURED / INTERPOLATED / NOT FILLED badge and the slow-motion factor actually
achieved.

Both point panels share one view of the whole forearm, seen by the caller's
:class:`~.review_camera.ReviewCamera` (orthographic, fitted to the forearm with
a small margin; how the camera is chosen is ``review_camera``'s job), drawn in its real
per-vertex colours (from the PLY), faded :data:`FOREARM_FADE` of the way to
white so the contacts and the trail stand out, under the contacts. A faint trail of the
contacts already shown (small pale blue-grey dots, :data:`TRAIL_COLOR` blended
at :data:`TRAIL_ALPHA`) builds up within a touch and is cleared when the touch
changes.

Contact colours (``colour_by``, required in the YAML):

* ``depth`` - each contact is filled with **inferno** by its penetration depth
  (``-signed_depth_mm``) on a colour range fixed for the whole block, and a
  colour bar labelled "penetration depth (mm)" is drawn under the panels.
  Patch identity is kept as a ring around each patch, in a ring palette of
  blues, greens, cyan and a dark grey that does not clash with inferno. The held panel
  shows the measured depths, the interpolated panel the depths carried
  through the morph.
* ``patch`` - each contact is filled with its patch colour (no colour bar).

Either way a patch (same clustering as the morph) keeps its colour from frame
to frame by matching patch centroids to the previous frame's (Hungarian on
Euclidean distance, at most :data:`TRACK_MAX_JUMP_MM`), so a finger keeps its
colour while it moves.

Depth display convention, replicated from the depth-field viewers (whose
modules cannot be imported here without PyVista/PyQt5 and the preprocessing
tree): the quantity shown is penetration = ``-signed_depth_mm``, the colormap
is inferno (never jet, see
``docs/development/knowledge-base/investigation-jet-colormap-perceptual-problems.md``),
and the range is fixed per block, ``(-max(signed), -min(signed))``
(``merging/contact_depth_field_series.py``,
``preprocessing/.../tactile_quantification/gui/contact_depth_field_viewer.py``
``COLORMAP``). The caller computes the range; this module only draws it.

Row sampling ("aligned", from Haonan's renderer): every anchor interval gets
``round(interval / sample_every_n_rows)`` (at least 1) evenly spaced frames, so
every anchor lands exactly on a frame. Played at ``playback_fps``, the video
runs ``playback_fps x sample_every_n_rows / rows_per_second`` times real time.

The video is a sequence of :class:`VideoSegment` s, each a run of those
sampled rows, optionally led in by a :class:`SeparatorCard` (a few frames of
text, no data). The whole block is one segment (:func:`whole_span_segments`);
which rows a caller cuts out, and why, is not this module's business.

Rendered by hand-rolled 3D projection + OpenCV drawing/encoding (mp4v), from
Haonan's ``interpolate_video.py``. No matplotlib (its rasteriser segfaults in
this conda env), no OpenGL, and no ``@``/``dot`` (the env's BLAS matmul
crashes).

It knows nothing about sessions, file layout, the DAG or the interpolation
algorithm: the caller passes cells, depth cells, flags, times, the colour
range, header text, the forearm and its colours, and an RGB frame source. Haonan's standalone CLI (lenient parser, silent skips, ST13-01 block
prefix) was removed in Phase 3 of
``docs/development/plans/active/contact-interpolation-import.md``; the review
workflow ``code/scripts/contact_interpolation_review.py`` replaces it.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Iterator, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .interpolate_contact_points import parse_depth_cells
from .review_camera import ReviewCamera
# Same clustering as the morph, so the colours show what the morph actually saw.
from .surface_morph import cluster_points, parse_contact_point_cells

logger = logging.getLogger(__name__)

PANEL = 480  # point panel W = H (px)
MARGIN = 24
HEADER_H = 96
TITLE_H = 24
FONT = cv2.FONT_HERSHEY_SIMPLEX
TEXT_COLOR = (30, 30, 30)
# Accumulated trail of the contacts shown within a touch: a pale blue-grey,
# blended at TRAIL_ALPHA over the forearm, so it reads as "past path" and not as
# a contact. It is used by no ring colour and lies far from inferno (a test
# asserts the colour distances), unlike the old mid grey (150, 150, 150), which
# was also a ring colour and merged into grey patches in whole-hand strokes.
TRAIL_COLOR = (225, 200, 175)    # BGR = RGB (175, 200, 225), light steel blue
TRAIL_ALPHA = 0.6
TRAIL_RADIUS = 1
# The forearm is drawn in its real per-vertex colours, faded this fraction of
# the way to white: its darker vertices (shadowed edges) would otherwise read as
# shallow contacts at inferno's black end, and the trail would vanish on them.
FOREARM_FADE = 0.4
PATCH_COLORS = [(0, 90, 230), (200, 60, 0), (40, 160, 40), (170, 0, 160),
                (20, 190, 210), (130, 120, 0), (60, 60, 140)]  # BGR, colour_by = patch
# colour_by = depth: patch rings in blues, greens, cyan and a dark grey, away
# from inferno's black-purple-red-orange-yellow and from TRAIL_COLOR.
RING_COLORS = [(230, 110, 0), (60, 170, 30), (255, 200, 0), (130, 70, 0),
               (180, 200, 0), (60, 100, 20), (90, 90, 90)]  # BGR
COLOUR_BY_MODES = ("depth", "patch")
# Inferno as a 256-entry BGR lookup table (OpenCV's own colormap; matplotlib is
# not used here, see above). Index 0 = shallowest, 255 = deepest.
INFERNO_BGR = cv2.applyColorMap(np.arange(256, dtype=np.uint8)[:, None],
                                cv2.COLORMAP_INFERNO)[:, 0, :]
COLOUR_BAR_TITLE = "penetration depth (mm)"
COLOUR_BAR_H = 40
COLOUR_BAR_W = 360
POINT_RADIUS = 3
RING_WIDTH = 2  # px of patch ring around the depth-filled contacts
BADGES = {  # label -> BGR background
    "MEASURED": (60, 150, 40),
    "INTERPOLATED": (0, 130, 240),
    "NOT FILLED": (130, 130, 130),
}
HELD_TITLE = "HELD ORIGINAL (last Kinect frame)"
INTERPOLATED_TITLE = "INTERPOLATED"
BBOX_PAD_FRACTION = 0.05
TRACK_MAX_JUMP_MM = 20.0  # a patch centroid moving further than this gets a new colour


@dataclass(frozen=True)
class RenderParams:
    """Rendering options; all come from the review DAG YAML."""

    sample_every_n_rows: int
    playback_fps: float
    cluster_eps: float
    min_cluster_size: int
    colour_by: str  # 'depth' | 'patch'

    def __post_init__(self):
        if self.colour_by not in COLOUR_BY_MODES:
            raise ValueError(f"colour_by must be one of {COLOUR_BY_MODES}, got {self.colour_by!r}")
        if int(self.sample_every_n_rows) < 1:
            raise ValueError(f"sample_every_n_rows must be >= 1, got {self.sample_every_n_rows!r}")
        if not float(self.playback_fps) > 0:
            raise ValueError(f"playback_fps must be > 0, got {self.playback_fps!r}")


# --------------------------------------------------------------- 3D projection
def _rotate(d: np.ndarray, R: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rotate centered points ``d`` (N,3); return screen u, v and depth.

    Element-wise (no ``@`` / ``dot``) because numpy's BLAS matmul crashes here.
    ``R`` is a :class:`ReviewCamera` rotation: screen u = row 0 (right),
    v = row 2 (up), depth = row 1 (away from the viewer).
    """
    u = d[:, 0] * R[0, 0] + d[:, 1] * R[0, 1] + d[:, 2] * R[0, 2]
    v = d[:, 0] * R[2, 0] + d[:, 1] * R[2, 1] + d[:, 2] * R[2, 2]
    depth = d[:, 0] * R[1, 0] + d[:, 1] * R[1, 1] + d[:, 2] * R[1, 2]
    return u, v, depth


def _make_view(points: np.ndarray, camera: ReviewCamera) -> dict:
    """A view of ``camera`` that fits ``points`` (the whole forearm) into the panel.

    The padded bounding box of the projected points is scaled to fit the area
    under the panel title and centred in it along both screen axes.
    """
    lo, hi = points.min(0), points.max(0)
    center = (lo + hi) / 2
    R = camera.rotation
    u, v, _ = _rotate(points - center, R)
    pad_u = (u.max() - u.min()) * BBOX_PAD_FRACTION
    pad_v = (v.max() - v.min()) * BBOX_PAD_FRACTION
    span_u = u.max() - u.min() + 2 * pad_u + 1e-9
    span_v = v.max() - v.min() + 2 * pad_v + 1e-9
    width, height = PANEL - 2 * MARGIN, PANEL - 2 * MARGIN - TITLE_H
    scale = min(width / span_u, height / span_v)
    return dict(R=R, center=center, scale=scale, umin=u.min() - pad_u, vmin=v.min() - pad_v,
                offset_u=(width - span_u * scale) / 2, offset_v=(height - span_v * scale) / 2)


def _project(pts: np.ndarray, view: dict) -> Tuple[np.ndarray, np.ndarray]:
    p = np.asarray(pts, dtype=float)
    if p.ndim == 1:
        p = p[None, :]
    u, v, depth = _rotate(p - view["center"], view["R"])
    x = MARGIN + view["offset_u"] + (u - view["umin"]) * view["scale"]
    y = PANEL - (MARGIN + view["offset_v"] + (v - view["vmin"]) * view["scale"])
    return np.column_stack([x, y]), depth


def _draw_points(canvas, pts, view, color, radius):
    """Draw ``pts``; ``color`` is one BGR tuple, or one per point."""
    if not len(pts):
        return
    px, depth = _project(pts, view)
    per_point = not isinstance(color, tuple)
    for i in np.argsort(-depth):  # painter's order: far first
        x, y = px[i]
        if 0 <= x < PANEL and 0 <= y < PANEL:
            cv2.circle(canvas, (int(x), int(y)), radius,
                       color[i] if per_point else color, -1, cv2.LINE_AA)


# ------------------------------------------------------------ patch colouring
class PatchColours:
    """Colours contact patches so a patch keeps its colour from frame to frame.

    Patches are matched to the previous frame's by centroid (Hungarian on
    Euclidean distance). A matched patch within :data:`TRACK_MAX_JUMP_MM`
    inherits the colour; any other patch takes the lowest colour not in use.
    ``reset()`` forgets the previous frame (new touch, or a frame with no
    contact).
    """

    def __init__(self, eps: float, min_size: int, palette: Sequence[Tuple[int, int, int]]):
        if not len(palette):
            raise ValueError("the patch palette is empty")
        self._eps, self._min_size = eps, min_size
        self._palette = list(palette)
        self._previous: List[Tuple[np.ndarray, int]] = []

    def reset(self) -> None:
        self._previous = []

    def __call__(self, pts: np.ndarray):
        if len(pts) == 0:
            self.reset()
            return []
        labels = cluster_points(pts, self._eps, self._min_size)
        n_patches = int(labels.max()) + 1
        centroids = np.stack([pts[labels == g].mean(axis=0) for g in range(n_patches)])
        colour_of = [-1] * n_patches
        if self._previous:
            previous = np.stack([c for c, _ in self._previous])
            distance = np.sqrt(((centroids[:, None, :] - previous[None, :, :]) ** 2).sum(axis=2))
            for i, j in zip(*linear_sum_assignment(distance)):
                if distance[i, j] <= TRACK_MAX_JUMP_MM:
                    colour_of[i] = self._previous[j][1]
        for i in range(n_patches):
            if colour_of[i] < 0:
                used = set(colour_of)
                colour_of[i] = next(c for c in range(len(self._palette) + n_patches)
                                    if c not in used)
        self._previous = [(centroids[i], colour_of[i]) for i in range(n_patches)]
        return [self._palette[colour_of[g] % len(self._palette)] for g in labels]


# ------------------------------------------------------------- depth colouring
def penetration_colours(signed_depth_mm: np.ndarray,
                        clim: Tuple[float, float]) -> List[Tuple[int, int, int]]:
    """Inferno BGR colour of each depth, penetration ``-signed`` on ``clim``.

    Raises if a penetration lies outside ``clim``: the range is the block's
    own, so every depth shown must fall inside it.
    """
    low, high = float(clim[0]), float(clim[1])
    penetration = -np.asarray(signed_depth_mm, dtype=np.float64)
    tolerance = 1e-9 * max(1.0, abs(low), abs(high))
    outside = (penetration < low - tolerance) | (penetration > high + tolerance)
    if outside.any():
        raise ValueError(f"penetration {penetration[outside][0]:.6f} mm lies outside the "
                         f"block's colour range [{low:.6f}, {high:.6f}] mm")
    index = np.clip(np.round((penetration - low) / (high - low) * 255), 0, 255).astype(np.int64)
    return [tuple(int(c) for c in INFERNO_BGR[i]) for i in index]


def validate_colour_range(clim: Tuple[float, float]) -> Tuple[float, float]:
    low, high = float(clim[0]), float(clim[1])
    if not (np.isfinite(low) and np.isfinite(high) and high > low):
        raise ValueError(f"colour range must be finite with high > low, got {clim!r}")
    return low, high


def colour_bar_strip(width: int, clim: Tuple[float, float]) -> np.ndarray:
    """The colour bar under the panels: title, inferno gradient, both range ends.

    The gradient runs over ``COLOUR_BAR_W`` px, from ``INFERNO_BGR[0]`` at the
    shallow end (``clim[0]``) to ``INFERNO_BGR[255]`` at the deep end.
    """
    low, high = validate_colour_range(clim)
    strip = np.full((COLOUR_BAR_H, width, 3), 245, np.uint8)
    (title_w, _), _ = cv2.getTextSize(COLOUR_BAR_TITLE, FONT, 0.55, 1)
    cv2.putText(strip, COLOUR_BAR_TITLE, (10, 26), FONT, 0.55, TEXT_COLOR, 1, cv2.LINE_AA)
    low_text, high_text = _limit_text(low), _limit_text(high)
    (low_w, _), _ = cv2.getTextSize(low_text, FONT, 0.5, 1)
    x0 = 10 + title_w + 20 + low_w + 8
    x1 = x0 + COLOUR_BAR_W
    if x1 + 80 > width:
        raise ValueError(f"a {width} px strip is too narrow for the colour bar")
    index = np.round(np.linspace(0, 255, COLOUR_BAR_W)).astype(np.int64)
    strip[10:30, x0:x1] = INFERNO_BGR[index][None, :, :]
    cv2.rectangle(strip, (x0 - 1, 9), (x1, 30), (90, 90, 90), 1)
    cv2.putText(strip, low_text, (x0 - 8 - low_w, 26), FONT, 0.5, TEXT_COLOR, 1, cv2.LINE_AA)
    cv2.putText(strip, high_text, (x1 + 8, 26), FONT, 0.5, TEXT_COLOR, 1, cv2.LINE_AA)
    return strip


def _limit_text(value: float) -> str:
    """A colour bar limit to 2 decimals; |value| < 0.005 prints "0.00", never "-0.00"."""
    return "0.00" if abs(value) < 0.005 else f"{value:.2f}"


def _blend_trail(base: np.ndarray, trail_mask: np.ndarray) -> np.ndarray:
    """``base`` with :data:`TRAIL_COLOR` blended over it where ``trail_mask`` > 0.

    ``trail_mask`` is uint8 coverage (255 = full dot); the trail's opacity is
    ``TRAIL_ALPHA`` times the coverage.
    """
    alpha = trail_mask.astype(np.float32)[:, :, None] * (TRAIL_ALPHA / 255.0)
    out = base.astype(np.float32) * (1.0 - alpha) + np.float32(TRAIL_COLOR) * alpha
    return np.round(out).astype(np.uint8)


def _stamp_trail(trail_mask: np.ndarray, pts, view) -> None:
    """Add the dots of ``pts`` to ``trail_mask`` (uint8 coverage, PANEL x PANEL)."""
    if not len(pts):
        return
    px, _ = _project(pts, view)
    for x, y in px:
        if 0 <= x < PANEL and 0 <= y < PANEL:
            cv2.circle(trail_mask, (int(x), int(y)), TRAIL_RADIUS, 255, -1, cv2.LINE_AA)


def _draw_contacts(canvas, pts, view, patch_colours, depth_colours, colour_by: str) -> None:
    """Contacts of one panel: patch fill, or inferno fill inside patch rings."""
    if colour_by == "patch":
        _draw_points(canvas, pts, view, patch_colours, POINT_RADIUS)
        return
    # Rings first, then every fill on top: each patch gets one outline around
    # the union of its points instead of a ring cutting through its neighbours.
    _draw_points(canvas, pts, view, patch_colours, POINT_RADIUS + RING_WIDTH)
    _draw_points(canvas, pts, view, depth_colours, POINT_RADIUS)


# ------------------------------------------------------------------- sampling
def aligned_sample_rows(anchor_rows: np.ndarray, sample_every_n_rows: int) -> np.ndarray:
    """Rows from the first to the last anchor, every anchor on a frame.

    Each anchor interval ``[a, b)`` gets ``max(1, round((b - a) / n))`` evenly
    spaced rows starting at ``a``; the last anchor closes the sequence.
    """
    anchors = np.asarray(anchor_rows, dtype=np.int64)
    if len(anchors) < 2:
        raise ValueError(f"a review video needs >= 2 anchor rows, got {len(anchors)}")
    if (np.diff(anchors) <= 0).any():
        raise ValueError("anchor rows must be strictly increasing")
    rows: List[int] = []
    for a, b in zip(anchors[:-1].tolist(), anchors[1:].tolist()):
        per = max(1, int(round((b - a) / sample_every_n_rows)))
        rows.extend(np.unique(np.linspace(a, b, per, endpoint=False).round().astype(int)).tolist())
    rows.append(int(anchors[-1]))
    return np.asarray(rows, dtype=np.int64)


def _require_same_counts(point_offsets, depth_offsets, rows, what: str) -> None:
    n_points, n_depths = np.diff(point_offsets), np.diff(depth_offsets)
    if len(n_points) != len(n_depths) or (n_points != n_depths).any():
        i = int(np.flatnonzero(n_points != n_depths)[0])
        raise ValueError(f"{what}: row {int(rows[i])} has {int(n_points[i])} contact point(s) "
                         f"but {int(n_depths[i])} depth(s)")


@dataclass(frozen=True)
class SeparatorCard:
    """``n_frames`` video frames showing ``text`` only (no panel, no data)."""

    text: str
    n_frames: int

    def __post_init__(self):
        if not self.text:
            raise ValueError("a separator card needs a text")
        if int(self.n_frames) < 1:
            raise ValueError(f"a separator card needs >= 1 frame, got {self.n_frames!r}")


@dataclass(frozen=True, eq=False)
class VideoSegment:
    """A run of sampled block rows, shown back to back, led in by an optional card."""

    rows: np.ndarray  # sampled rows (aligned_sample_rows of the block's anchors), increasing
    lead_in: Optional[SeparatorCard]


def whole_span_segments(anchor_rows: np.ndarray, sample_every_n_rows: int) -> List[VideoSegment]:
    """The whole block, first to last anchor, as one segment without a card."""
    return [VideoSegment(aligned_sample_rows(anchor_rows, sample_every_n_rows), None)]


def segment_rows(segments: Sequence[VideoSegment]) -> np.ndarray:
    """The data rows of ``segments``, concatenated; raises unless strictly increasing."""
    if not len(segments):
        raise ValueError("a review video needs >= 1 segment")
    parts = [np.asarray(s.rows, dtype=np.int64) for s in segments]
    if any(not len(p) for p in parts):
        raise ValueError("a video segment holds no row")
    rows = np.concatenate(parts)
    if (np.diff(rows) <= 0).any():
        raise ValueError("the rows of the video segments must be strictly increasing "
                         "(segments in time order, not overlapping)")
    return rows


# ------------------------------------------------------------------ layout
def _title(canvas, text: str):
    cv2.putText(canvas, text, (8, 18), FONT, 0.55, TEXT_COLOR, 1, cv2.LINE_AA)


def _rgb_panel(rgb: np.ndarray, frame_index: int) -> np.ndarray:
    """An RGB frame scaled to the panel height, as BGR for OpenCV."""
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"RGB frame {frame_index} has shape {rgb.shape}, expected (H, W, 3)")
    height, width = rgb.shape[:2]
    out_w = int(round(width * PANEL / height))
    out_w += out_w % 2  # even width keeps the encoder happy
    panel = cv2.resize(cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR), (out_w, PANEL),
                       interpolation=cv2.INTER_AREA)
    cv2.rectangle(panel, (0, 0), (out_w, TITLE_H + 4), (255, 255, 255), -1)
    _title(panel, f"KINECT RGB  (frame {frame_index})")
    return panel


def _separator_image(shape: Tuple[int, ...], text: str) -> np.ndarray:
    """A plain frame of ``shape`` with ``text`` centred (a :class:`SeparatorCard`)."""
    image = np.full(shape, 245, np.uint8)
    scale, thickness = 1.2, 2
    (tw, th), _ = cv2.getTextSize(text, FONT, scale, thickness)
    if tw + 20 > shape[1]:
        raise ValueError(f"separator text {text!r} is wider than the {shape[1]} px frame")
    cv2.putText(image, text, ((shape[1] - tw) // 2, (shape[0] + th) // 2), FONT, scale,
                TEXT_COLOR, thickness, cv2.LINE_AA)
    return image


def _header(width: int, lines: Sequence[str], badge: str) -> np.ndarray:
    strip = np.full((HEADER_H, width, 3), 245, np.uint8)
    y = 24
    for line in list(lines)[:3]:
        cv2.putText(strip, line, (10, y), FONT, 0.6, TEXT_COLOR, 1, cv2.LINE_AA)
        y += 26
    (tw, th), _ = cv2.getTextSize(badge, FONT, 0.9, 2)
    x0 = width - tw - 30
    cv2.rectangle(strip, (x0 - 12, 14), (x0 + tw + 12, 14 + th + 20), BADGES[badge], -1)
    cv2.putText(strip, badge, (x0, 14 + th + 10), FONT, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    return strip


# --------------------------------------------------------------------- video
@dataclass(frozen=True)
class RenderedVideo:
    path: Path
    sampled_rows: np.ndarray  # block rows shown by the data frames, in video order
    frame_rows: np.ndarray  # block row of each video frame, -1 on a separator frame
    n_frames: int
    duration_s: float
    slowmo_factor: float  # video plays at this fraction of real time
    colour_by: str
    penetration_clim_mm: Tuple[float, float]  # the colour range drawn (depth mode)


@dataclass(frozen=True)
class FrameContacts:
    """What one video frame shows in its two point panels.

    ``row`` is the sampled block row. ``held_points`` / ``held_depths`` are the
    contacts of the last anchor at or before it, with their measured signed
    depths (mm); ``shown_points`` / ``shown_depths`` those of the interpolated
    panel; ``status`` is one of :data:`BADGES`. Points are (N, 3) float64,
    depths (N,) float64, one depth per point.
    """

    row: int
    held_points: np.ndarray
    held_depths: np.ndarray
    shown_points: np.ndarray
    shown_depths: np.ndarray
    status: str


def frame_contacts_from_cells(
    *,
    original_cells: Sequence,
    interpolated_cells: Sequence,
    depth_cells: Sequence,
    is_interpolated: Sequence[bool],
    anchor_rows: np.ndarray,
    sampled_rows: np.ndarray,
) -> Iterator[FrameContacts]:
    """The frames of :func:`render_block_review`, from the review harness's string cells.

    Review source ``review_interpolation``. ``sampled_rows`` are the data rows
    of the video (:func:`segment_rows`), strictly increasing and at or after
    the first anchor. The cells are parsed once, up front, as before the frame
    source was split out; the other arguments are those of
    :func:`render_block_review`.
    """
    anchor_rows = np.asarray(anchor_rows, dtype=np.int64)
    rows = np.asarray(sampled_rows, dtype=np.int64)
    if not len(rows) or (np.diff(rows) <= 0).any() or rows[0] < anchor_rows[0]:
        raise ValueError("sampled rows must be strictly increasing and start at or after "
                         "the first anchor")
    flags = np.asarray(is_interpolated, dtype=bool)

    # Held original: parsed once per anchor, with the anchor's measured depths.
    labels = [f"row {r}" for r in anchor_rows.tolist()]
    coords, offsets = parse_contact_point_cells([original_cells[r] for r in anchor_rows], labels)
    held_depth, held_depth_offsets = parse_depth_cells([depth_cells[r] for r in anchor_rows],
                                                       labels)
    _require_same_counts(offsets, held_depth_offsets, anchor_rows, "held original")

    # Interpolated panel: anchor cell, filled cell or nothing.
    anchor_set = set(anchor_rows.tolist())
    status_of: List[str] = []
    shown_cells: List[str] = []
    shown_depth_cells: List[str] = []
    for r in rows.tolist():
        cell, depth_cell = interpolated_cells[r], depth_cells[r]
        if r in anchor_set:
            if flags[r]:
                raise ValueError(f"row {r} is an anchor but flagged as interpolated")
            status_of.append("MEASURED")
        elif flags[r]:
            status_of.append("INTERPOLATED")
        else:
            for value in (cell, depth_cell):
                if isinstance(value, str):
                    raise ValueError(f"row {r} carries {value!r} but is not flagged as "
                                     "interpolated")
            status_of.append("NOT FILLED")
            cell, depth_cell = "[]", "[]"
        shown_cells.append(cell)
        shown_depth_cells.append(depth_cell)
    row_labels = [f"row {r}" for r in rows]
    shown_coords, shown_offsets = parse_contact_point_cells(shown_cells, row_labels)
    shown_depths, shown_depth_offsets = parse_depth_cells(shown_depth_cells, row_labels)
    _require_same_counts(shown_offsets, shown_depth_offsets, rows, "interpolated")

    def frames() -> Iterator[FrameContacts]:
        for k, r in enumerate(rows.tolist()):
            held_k = int(np.searchsorted(anchor_rows, r, side="right")) - 1
            yield FrameContacts(
                row=r,
                held_points=coords[offsets[held_k]:offsets[held_k + 1]],
                held_depths=held_depth[held_depth_offsets[held_k]:held_depth_offsets[held_k + 1]],
                shown_points=shown_coords[shown_offsets[k]:shown_offsets[k + 1]],
                shown_depths=shown_depths[shown_depth_offsets[k]:shown_depth_offsets[k + 1]],
                status=status_of[k],
            )

    return frames()


def render_block_review(
    out_path: Path,
    *,
    original_cells: Sequence,
    interpolated_cells: Sequence,
    depth_cells: Sequence,
    is_interpolated: Sequence[bool],
    time_s: Sequence[float],
    anchor_rows: np.ndarray,
    anchor_frames: np.ndarray,
    anchor_labels: Sequence[str],
    forearm_vertices: np.ndarray,
    forearm_colours_rgb: np.ndarray,
    camera: ReviewCamera,
    penetration_clim_mm: Tuple[float, float],
    block_line: str,
    params: RenderParams,
    rgb_frame: Optional[Callable[[int], np.ndarray]],
    segments: Sequence[VideoSegment],
) -> RenderedVideo:
    """Write the side-by-side review video of one block: the rows of ``segments``.

    Args:
        out_path: The ``.mp4`` to write (its folder must exist).
        original_cells: The block's measured ``contact_points`` column, indexed
            by positional row (only the anchor rows are read).
        interpolated_cells: The block's ``contact_points_interpolated`` column.
        depth_cells: The block's ``contact_depths_interpolated`` column: the
            signed depth of each point of ``interpolated_cells``, same order.
            On anchor rows these are the measured depths of the anchor's
            points, which the held panel shows too.
        is_interpolated: The block's ``contact_points_is_interpolated`` column.
        time_s: The block's time column (s), for the header and the
            slow-motion factor.
        anchor_rows: The block's anchor rows (positional, increasing, >= 2).
        anchor_frames: The Kinect frame index of each of ``anchor_rows``.
        anchor_labels: Header text of each anchor's touch ("no touch" between
            touches); the trail is cleared when it changes.
        forearm_vertices: (N, 3) forearm cloud, same space as the contacts.
        forearm_colours_rgb: (N, 3) uint8 RGB colour of each forearm vertex.
        camera: The point panels' camera (``review_camera``); the view is
            fitted to the whole forearm with a small margin.
        penetration_clim_mm: The block's fixed colour range of the penetration
            (``-signed_depth_mm``), ``(low, high)`` with ``high > low``.
        block_line: First header line (session, block, ...).
        params: Sampling, playback and colour options.
        rgb_frame: Kinect frame index -> RGB image, called with non-decreasing
            indices, for the third panel; ``None`` for two panels.
        segments: What the video shows, in order: runs of the block's sampled
            rows (:func:`aligned_sample_rows` of ``anchor_rows``), each led in
            by an optional separator card. :func:`whole_span_segments` gives
            the whole block, first to last anchor.

    Raises:
        ValueError: on malformed cells, too few anchors, mismatched lengths, an
            interpolated cell on a row not flagged as interpolated (or the
            reverse), a depth cell whose count differs from its points, a
            depth outside the colour range, or forearm colours that do not
            match the vertices.
        RuntimeError: if the video cannot be opened for writing.
    """
    anchor_rows = np.asarray(anchor_rows, dtype=np.int64)
    if not len(anchor_rows) == len(anchor_frames) == len(anchor_labels):
        raise ValueError(f"{len(anchor_rows)} anchor rows, {len(anchor_frames)} frame indices "
                         f"and {len(anchor_labels)} labels")
    frames = frame_contacts_from_cells(
        original_cells=original_cells, interpolated_cells=interpolated_cells,
        depth_cells=depth_cells, is_interpolated=is_interpolated, anchor_rows=anchor_rows,
        sampled_rows=segment_rows(segments))
    return render_review_frames(
        out_path, frames=frames, time_s=time_s, anchor_rows=anchor_rows,
        anchor_frames=anchor_frames, anchor_labels=anchor_labels,
        forearm_vertices=forearm_vertices, forearm_colours_rgb=forearm_colours_rgb,
        camera=camera, penetration_clim_mm=penetration_clim_mm, block_line=block_line,
        params=params, rgb_frame=rgb_frame, segments=segments)


def render_review_frames(
    out_path: Path,
    *,
    frames: Iterable[FrameContacts],
    time_s: Sequence[float],
    anchor_rows: np.ndarray,
    anchor_frames: np.ndarray,
    anchor_labels: Sequence[str],
    forearm_vertices: np.ndarray,
    forearm_colours_rgb: np.ndarray,
    camera: ReviewCamera,
    penetration_clim_mm: Tuple[float, float],
    block_line: str,
    params: RenderParams,
    rgb_frame: Optional[Callable[[int], np.ndarray]],
    segments: Sequence[VideoSegment],
) -> RenderedVideo:
    """Draw and encode the video of one block from its per-frame contacts.

    ``segments`` say what the video shows, in order; ``frames`` gives one
    :class:`FrameContacts` per data row of the segments (:func:`segment_rows`),
    in that order. A segment's card, if any, is written as ``n_frames`` plain
    frames before its rows; a card cannot open the video (the frame size comes
    from the first data frame). The header's slow-motion factor is that of the
    block's sampling (first to last anchor), which every segment keeps.
    ``frames`` is consumed one frame at a time, so a streamed source keeps
    memory bounded.
    Where the contacts come from is the caller's business
    (:func:`frame_contacts_from_cells`, or the pipeline stage's outputs,
    ``review_stage_source``). The other arguments are those of
    :func:`render_block_review`.

    Raises:
        ValueError: if ``frames`` yields a row other than the next sampled
            row, too few or too many frames, points and depths of different
            lengths or an unknown status; and as :func:`render_block_review`.
        RuntimeError: if the video cannot be opened for writing.
    """
    anchor_rows = np.asarray(anchor_rows, dtype=np.int64)
    anchor_frames = np.asarray(anchor_frames, dtype=np.int64)
    if not len(anchor_rows) == len(anchor_frames) == len(anchor_labels):
        raise ValueError(f"{len(anchor_rows)} anchor rows, {len(anchor_frames)} frame indices "
                         f"and {len(anchor_labels)} labels")
    block_rows = aligned_sample_rows(anchor_rows, params.sample_every_n_rows)
    rows = segment_rows(segments)
    outside = ~np.isin(rows, block_rows)
    if outside.any():
        raise ValueError(f"row {int(rows[outside][0])} of the video segments is not a sampled "
                         "row of the block")
    if segments[0].lead_in is not None:
        raise ValueError("a separator card cannot open the video")
    times = np.asarray(time_s, dtype=np.float64)
    clim = validate_colour_range(penetration_clim_mm)

    forearm = np.asarray(forearm_vertices, dtype=np.float64)
    forearm_rgb = np.asarray(forearm_colours_rgb)
    if forearm_rgb.shape != forearm.shape or forearm_rgb.dtype != np.uint8:
        raise ValueError(f"forearm colours {forearm_rgb.shape} {forearm_rgb.dtype} do not match "
                         f"the forearm vertices {forearm.shape} (uint8 RGB expected)")
    if not isinstance(camera, ReviewCamera):
        raise TypeError(f"camera must be a ReviewCamera, got {type(camera).__name__}")
    view = _make_view(forearm, camera)
    base = np.full((PANEL, PANEL, 3), 255, np.uint8)
    # Faded towards white (FOREARM_FADE), RGB -> BGR for OpenCV, as Python int
    # tuples (cv2 rejects numpy scalars).
    faded = np.round(forearm_rgb * (1.0 - FOREARM_FADE) + 255.0 * FOREARM_FADE).astype(int)
    _draw_points(base, forearm, view, [tuple(int(c) for c in rgb[::-1]) for rgb in faded], 2)
    trail_left = np.zeros((PANEL, PANEL), np.uint8)
    trail_right = np.zeros((PANEL, PANEL), np.uint8)
    palette = RING_COLORS if params.colour_by == "depth" else PATCH_COLORS
    colours_left = PatchColours(params.cluster_eps, params.min_cluster_size, palette)
    colours_right = PatchColours(params.cluster_eps, params.min_cluster_size, palette)
    bar = colour_bar_strip if params.colour_by == "depth" else None

    n_frames = len(rows) + sum(int(s.lead_in.n_frames) for s in segments
                               if s.lead_in is not None)
    duration_s = n_frames / float(params.playback_fps)
    # The block's sampling rate, kept by every segment.
    real_s = float(times[block_rows[-1]] - times[block_rows[0]])
    if not np.isfinite(real_s) or real_s <= 0:
        raise ValueError(f"time does not increase over the block ({real_s} s)")
    factor = real_s / (len(block_rows) / float(params.playback_fps))
    slowmo = f"playback x{factor:.3f} of real time ({1 / factor:.1f}x slower)"

    rgb_panel: Tuple[int, Optional[np.ndarray]] = (-1, None)
    colour_bar: Optional[np.ndarray] = None
    current_label = None
    writer: Optional[cv2.VideoWriter] = None
    frame_iter = iter(frames)
    plan: List[object] = []  # per video frame: a sampled row (int) or a SeparatorCard
    for segment in segments:
        if segment.lead_in is not None:
            plan += [segment.lead_in] * int(segment.lead_in.n_frames)
        plan += np.asarray(segment.rows, dtype=np.int64).tolist()
    frame_rows: List[int] = []
    card: Tuple[Optional[SeparatorCard], Optional[np.ndarray]] = (None, None)
    try:
        for k, r in enumerate(plan):
            if isinstance(r, SeparatorCard):  # never first: the image size is known
                if card[0] is not r:
                    card = (r, _separator_image(image.shape, r.text))
                writer.write(card[1])
                frame_rows.append(-1)
                continue
            contacts = next(frame_iter, None)
            if contacts is None:
                raise ValueError(f"the frame source ended after {len(frame_rows)} of "
                                 f"{n_frames} frames")
            if contacts.row != r:
                raise ValueError(f"frame {k}: the frame source gave row {contacts.row}, "
                                 f"the sampled row is {r}")
            if contacts.status not in BADGES:
                raise ValueError(f"row {r}: unknown status {contacts.status!r}")
            for what, points, depths in (("held", contacts.held_points, contacts.held_depths),
                                         ("shown", contacts.shown_points, contacts.shown_depths)):
                if len(points) != len(depths):
                    raise ValueError(f"row {r}: {len(points)} {what} point(s) but "
                                     f"{len(depths)} depth(s)")
            held_k = int(np.searchsorted(anchor_rows, r, side="right")) - 1
            frame_index = int(anchor_frames[held_k])
            if anchor_labels[held_k] != current_label:  # new touch: clear trails
                current_label = anchor_labels[held_k]
                trail_left[:] = 0
                trail_right[:] = 0
                colours_left.reset()
                colours_right.reset()

            left = _blend_trail(base, trail_left)
            pts = contacts.held_points
            _draw_contacts(left, pts, view, colours_left(pts),
                           penetration_colours(contacts.held_depths, clim), params.colour_by)
            _title(left, HELD_TITLE)
            _stamp_trail(trail_left, pts, view)

            right = _blend_trail(base, trail_right)
            pts = contacts.shown_points
            _draw_contacts(right, pts, view, colours_right(pts),
                           penetration_colours(contacts.shown_depths, clim), params.colour_by)
            _title(right, INTERPOLATED_TITLE)  # the status is the header badge
            _stamp_trail(trail_right, pts, view)

            separator = np.full((PANEL, 4, 3), 90, np.uint8)
            panels = [left, separator, right]
            if rgb_frame is not None:
                if rgb_panel[0] != frame_index:
                    rgb_panel = (frame_index, _rgb_panel(rgb_frame(frame_index), frame_index))
                panels += [separator, rgb_panel[1]]
            body = np.hstack(panels)
            status = (f"t = {times[r]:.3f} s   Kinect frame {frame_index}   row {r}   "
                      f"video {k / params.playback_fps:.1f} s ({k + 1}/{n_frames})   {slowmo}")
            header = _header(body.shape[1], [block_line, current_label, status], contacts.status)
            parts = [header, body]
            if bar is not None:
                if colour_bar is None or colour_bar.shape[1] != body.shape[1]:
                    colour_bar = bar(body.shape[1], clim)
                parts.append(colour_bar)
            image = np.vstack(parts)

            if writer is None:
                writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                         float(params.playback_fps),
                                         (image.shape[1], image.shape[0]))
                if not writer.isOpened():
                    raise RuntimeError(f"cannot open {out_path} for writing (mp4v)")
            writer.write(image)
            frame_rows.append(r)
        if next(frame_iter, None) is not None:
            raise ValueError(f"the frame source holds more than the {len(rows)} sampled rows")
    finally:
        if writer is not None:
            writer.release()
    logger.info("Wrote %s (%d frames, %.0f s of video, %s)", out_path.name, n_frames,
                duration_s, slowmo)
    return RenderedVideo(out_path, rows, np.asarray(frame_rows, dtype=np.int64), n_frames,
                         duration_s, factor, params.colour_by, clim)
