"""The 3D half of the old-versus-new depth viewer: two linked views, no Qt.

Works on any PyVista plotter of shape ``(1, 2)``: a ``QtInteractor`` in the window and
an off-screen ``pv.Plotter`` for a rendered check, so a check exercises the code the
window runs.  Same invariants as ``contact_depth_field_viewer``:

- Actors are registered once; a frame mutates datasets in place, never ``add_mesh``.
- The colour range is explicit and re-asserted after each dataset swap: never per frame.
- ``ResetCameraClippingRange`` runs before every render.
- ``inferno``, for its monotonic lightness.

The touched part of the scan is its own opaque actor, whatever the scan's transparency:
blended colours would no longer read against the colour bar.  Transparency stays on VTK's
default order-independent pass; depth peeling left the translucent actors blank off screen.

Markers and the emphasised lines are real geometry sized in millimetres.  The other lines
are one pixel-sized batch: a tube per touched vertex would be thousands of tubes per frame.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import pyvista as pv

from ..model.contact_depth_comparison import (
    ComparisonBlock,
    ComparisonFrame,
    instruction_lines,
    lines_to_draw,
    no_value_dashes,
    reason_text,
)

__all__ = [
    "DEFAULT_DEPTH_MAX_MM",
    "DEFAULT_HAND_OPACITY",
    "DEFAULT_MAX_LINES",
    "DEFAULT_SCAN_OPACITY",
    "ContactDepthComparisonScene",
]

#: Default top of the colour scale.  Same on both sides and across frames; 30 mm covers
#: most frames (whole-hand medians are 16 mm).  Deeper vertices take the out-of-range colour.
DEFAULT_DEPTH_MAX_MM: float = 30.0

_SCALAR = "depth_mm"
_COLORMAP = "inferno"
_BACKGROUND = "#22262c"
_SCAN_COLOR = "#a8a8a8"
_HAND_COLOR = "#e8a06c"
_LINE_COLOR = "#56b4e9"
_EMPHASIS_COLOR = "#ffffff"
_NO_VALUE_COLOR = "#ff4fd8"
_ARROW_COLOR = "#ffd84d"
_ABOVE_RANGE_COLOR = "#39ff14"
_FLAG_COLOR = "#ff8c42"
_TEXT_COLOR = "#f2f2f2"

_EMPHASIS_RADIUS_MM = 0.5
_VERTEX_MARKER_RADIUS_MM = 2.0
_END_MARKER_RADIUS_MM = 1.4
_NO_VALUE_MARKER_RADIUS_MM = 1.0
_ARROW_LENGTH_MM = 30.0
_THIN_LINE_WIDTH_PX = 1.2
_NO_CONTACT_HALF_HEIGHT_MM = 70.0
_NO_VALUE_DASH_WIDTH_PX = 2.0
DEFAULT_HAND_OPACITY = 0.25
DEFAULT_SCAN_OPACITY = 0.35

#: Thin lines drawn per side and frame.  A whole-hand patch has thousands of touched
#: vertices, whose lines would be a solid wall hiding the patch and the emphasised line.  The
#: count drawn is printed on screen, and the window's control goes up to every line.
DEFAULT_MAX_LINES = 300

_SIDE_TITLES = (
    "OLD: nearest hand surface, any direction",
    "NEW: along the scan's mean normal",
)


@dataclass
class _Side:
    """One view's datasets and actors."""

    index: int
    scan: pv.PolyData
    patch: pv.PolyData
    hand: pv.PolyData
    lines: pv.PolyData
    emphasis: pv.PolyData
    markers: pv.PolyData
    no_value_lines: pv.PolyData
    no_value_markers: pv.PolyData
    arrow: pv.PolyData
    actors: Dict[str, object]
    text: object


def _empty() -> pv.PolyData:
    return pv.PolyData(np.empty((0, 3), dtype=np.float32))


def _segments(starts: np.ndarray, ends: np.ndarray) -> pv.PolyData:
    count = len(starts)
    if count == 0:
        return _empty()
    points = np.vstack([starts, ends]).astype(np.float32)
    cells = np.column_stack(
        [np.full(count, 2), np.arange(count), np.arange(count) + count]
    ).ravel()
    return pv.PolyData(points, lines=cells)


def _balls(centres: np.ndarray, radius_mm: float) -> pv.PolyData:
    """Spheres of a real radius in millimetres, one dataset."""
    if len(centres) == 0:
        return _empty()
    glyph = pv.Sphere(radius=radius_mm, theta_resolution=12, phi_resolution=12)
    return pv.PolyData(centres.astype(np.float32)).glyph(geom=glyph, scale=False, orient=False)


def _forearm_polydata(block: ComparisonBlock, key: int) -> pv.PolyData:
    mesh = block.forearm_mesh(key)
    triangles = np.asarray(mesh.triangles)
    faces = np.column_stack([np.full(len(triangles), 3), triangles]).ravel()
    scan = pv.PolyData(np.asarray(mesh.vertices).astype(np.float32), faces)
    # Smooth normals: on flat facets the scanner's noise shows as streaks.
    return scan.compute_normals(cell_normals=False, point_normals=True, auto_orient_normals=False)


def _patch_polydata(
    vertices: np.ndarray, triangles: np.ndarray, vertex_ids: np.ndarray, field: np.ndarray
) -> pv.PolyData:
    """The scan's triangles whose three vertices are touched, with the field on them.

    Touched vertices with no triangle of their own are left out of the surface; no-value
    vertices keep their own markers, so none goes unseen.
    """
    touched = np.zeros(len(vertices), dtype=bool)
    touched[vertex_ids] = True
    kept = triangles[touched[triangles].all(axis=1)]
    if len(kept) == 0:
        patch = _empty()
        patch[_SCALAR] = np.empty((0,), dtype=np.float64)
        return patch
    local = np.full(len(vertices), -1, dtype=np.int64)
    local[vertex_ids] = np.arange(len(vertex_ids))
    faces = np.column_stack([np.full(len(kept), 3), local[kept]]).ravel()
    patch = pv.PolyData(vertices[vertex_ids].astype(np.float32), faces)
    patch[_SCALAR] = field
    return patch


class ContactDepthComparisonScene:
    """Draw old and new depth of one frame in two views sharing one camera.

    Args:
        plotter: A PyVista plotter of shape ``(1, 2)``.
        depth_max_mm: Top of the fixed colour scale.

    Raises:
        ValueError: If the plotter is not one row of two views.
    """

    def __init__(self, plotter: pv.BasePlotter, *, depth_max_mm: float = DEFAULT_DEPTH_MAX_MM) -> None:
        if len(plotter.renderers) != 2:
            raise ValueError(f"The scene needs two views, the plotter has {len(plotter.renderers)}.")
        self._plotter = plotter
        self._clim: Tuple[float, float] = self._checked_clim(depth_max_mm)
        self._block: Optional[ComparisonBlock] = None
        self._frame: Optional[ComparisonFrame] = None
        self._forearm_key: Optional[int] = None
        self._triangle_count: int = -1
        self._lines_visible = True
        self._max_lines = DEFAULT_MAX_LINES
        self._hand_opacity = DEFAULT_HAND_OPACITY
        self._scan_opacity = DEFAULT_SCAN_OPACITY

        plotter.theme.allow_empty_mesh = True
        plotter.set_background(_BACKGROUND)
        # One camera object in both renderers: this is the whole of the link.
        plotter.link_views()
        self._sides = tuple(self._build_side(i) for i in range(2))
        self._camera = plotter.renderers[0].camera
        if plotter.renderers[0].GetActiveCamera() is not plotter.renderers[1].GetActiveCamera():
            raise RuntimeError("link_views left the two views with different cameras.")

    @staticmethod
    def _checked_clim(depth_max_mm: float) -> Tuple[float, float]:
        if not np.isfinite(depth_max_mm) or depth_max_mm <= 0.0:
            raise ValueError(f"The colour scale's top must be finite and positive, got {depth_max_mm!r}.")
        return (0.0, float(depth_max_mm))

    def _build_side(self, index: int) -> _Side:
        plotter = self._plotter
        plotter.subplot(0, index)
        scan, hand = _empty(), _empty()
        patch = _empty()
        patch[_SCALAR] = np.empty((0,), dtype=np.float64)
        lines, emphasis, markers = _empty(), _empty(), _empty()
        no_value_lines, no_value_markers, arrow = _empty(), _empty(), _empty()
        name = ("old", "new")[index]
        actors = {
            "scan": plotter.add_mesh(
                scan, color=_SCAN_COLOR, opacity=self._scan_opacity, name=f"scan_{name}", copy_mesh=False, render=False
            ),
            "patch": plotter.add_mesh(
                patch,
                scalars=_SCALAR,
                cmap=_COLORMAP,
                clim=self._clim,
                nan_color=_NO_VALUE_COLOR,
                above_color=_ABOVE_RANGE_COLOR,
                interpolate_before_map=True,
                lighting=False,  # Lit colours would no longer read against the bar.
                show_scalar_bar=True,
                scalar_bar_args={
                    "title": f"{name.upper()} depth (mm)",
                    "vertical": True,
                    "n_labels": 7,
                    "fmt": "%.0f",
                    "title_font_size": 16,
                    "label_font_size": 14,
                    "color": _TEXT_COLOR,
                    "position_x": 0.87,
                    "position_y": 0.2,
                    "width": 0.07,
                    "height": 0.55,
                },
                name=f"patch_{name}",
                copy_mesh=False, render=False,
            ),
            "hand": plotter.add_mesh(
                hand, color=_HAND_COLOR, opacity=self._hand_opacity, name=f"hand_{name}", copy_mesh=False, render=False
            ),
            "lines": plotter.add_mesh(
                lines, color=_LINE_COLOR, line_width=_THIN_LINE_WIDTH_PX, name=f"lines_{name}", copy_mesh=False, render=False
            ),
            "emphasis": plotter.add_mesh(
                emphasis, color=_EMPHASIS_COLOR, lighting=False, name=f"emphasis_{name}", copy_mesh=False, render=False
            ),
            "markers": plotter.add_mesh(
                markers, color=_EMPHASIS_COLOR, lighting=False, name=f"markers_{name}", copy_mesh=False, render=False
            ),
            "no_value_lines": plotter.add_mesh(
                no_value_lines,
                color=_NO_VALUE_COLOR,
                line_width=_NO_VALUE_DASH_WIDTH_PX,
                name=f"no_value_lines_{name}",
                copy_mesh=False, render=False,
            ),
            "no_value_markers": plotter.add_mesh(
                no_value_markers, color=_NO_VALUE_COLOR, lighting=False, name=f"no_value_markers_{name}", copy_mesh=False, render=False
            ),
            "arrow": plotter.add_mesh(arrow, color=_ARROW_COLOR, name=f"arrow_{name}", copy_mesh=False, render=False),
        }
        text = plotter.add_text(
            "", position="upper_left", font_size=11, color=_TEXT_COLOR, name=f"text_{name}", render=False
        )
        plotter.add_axes(interactive=False, color=_TEXT_COLOR)
        return _Side(
            index, scan, patch, hand, lines, emphasis, markers, no_value_lines, no_value_markers, arrow, actors, text
        )

    # ------------------------------------------------------------------
    # Block and frame
    # ------------------------------------------------------------------

    def set_block(self, block: ComparisonBlock) -> None:
        """Show another block: the next :meth:`update` swaps every dataset."""
        self._block = block
        self._frame = None
        self._forearm_key = None
        self._triangle_count = -1

    def update(self, frame: ComparisonFrame) -> None:
        """Draw one frame, keeping the camera, and render."""
        if self._block is None:
            raise RuntimeError("set_block must run before update.")
        self._frame = frame
        self._update_hand(frame)
        self._update_forearm(frame)
        self._draw_lines()
        self._update_text(frame)
        self.render()

    def _update_hand(self, frame: ComparisonFrame) -> None:
        count = len(frame.hand_triangles)
        for side in self._sides:
            if count == self._triangle_count:
                side.hand.points = frame.hand_vertices.astype(np.float32)
                side.hand.Modified()
            else:
                faces = np.column_stack([np.full(count, 3), frame.hand_triangles]).ravel()
                side.hand.DeepCopy(pv.PolyData(frame.hand_vertices.astype(np.float32), faces))
                side.hand.Modified()
        self._triangle_count = count

    def _update_forearm(self, frame: ComparisonFrame) -> None:
        if frame.forearm_key != self._forearm_key:
            scan = _forearm_polydata(self._block, frame.forearm_key)
            for side in self._sides:
                side.scan.DeepCopy(scan)
                side.scan.Modified()
            self._forearm_key = frame.forearm_key
        mesh = self._block.forearm_mesh(frame.forearm_key)
        vertices = np.asarray(mesh.vertices)
        triangles = np.asarray(mesh.triangles)
        for side, field in zip(self._sides, (frame.old_field_mm, frame.new_field_mm)):
            side.patch.DeepCopy(_patch_polydata(vertices, triangles, frame.vertex_ids, field))
            side.patch.set_active_scalars(_SCALAR)
            side.patch.Modified()
            side.actors["patch"].mapper.scalar_range = self._clim

    def _draw_lines(self) -> None:
        frame = self._frame
        if frame is None:
            return
        old, new = self._sides
        if not self._lines_visible or not frame.contact:
            for side in self._sides:
                for dataset in (
                    side.lines,
                    side.emphasis,
                    side.markers,
                    side.no_value_lines,
                    side.no_value_markers,
                    side.arrow,
                ):
                    dataset.DeepCopy(_empty())
            return

        everyone = np.ones(len(frame.points), dtype=bool)
        indices = lines_to_draw(everyone, frame.old_emphasis, self._max_lines)
        old.lines.DeepCopy(_segments(frame.points[indices], frame.old_ends[indices]))
        self._draw_emphasis(old, frame.points, frame.old_ends, frame.old_emphasis)
        for dataset in (old.no_value_lines, old.no_value_markers, old.arrow):
            dataset.DeepCopy(_empty())

        no_value = frame.no_value_mask
        indices = lines_to_draw(~no_value, frame.new_emphasis, self._max_lines)
        new.lines.DeepCopy(_segments(frame.points[indices], frame.new_ends[indices]))
        self._draw_emphasis(new, frame.points, frame.new_ends, frame.new_emphasis)
        # No-value vertices are few and matter: never thinned out.
        new.no_value_lines.DeepCopy(_segments(*no_value_dashes(frame.points[no_value], frame.mean_normal)))
        new.no_value_markers.DeepCopy(_balls(frame.points[no_value], _NO_VALUE_MARKER_RADIUS_MM))
        anchor = (
            frame.points[frame.new_emphasis]
            if frame.new_emphasis is not None
            else frame.points.mean(axis=0)
        )
        new.arrow.DeepCopy(
            pv.Arrow(
                start=anchor,
                direction=frame.mean_normal,
                scale=_ARROW_LENGTH_MM,
                tip_length=0.2,
                tip_radius=0.06,
                shaft_radius=0.02,
            )
        )

    @staticmethod
    def _draw_emphasis(side: _Side, points: np.ndarray, ends: np.ndarray, emphasis: Optional[int]) -> None:
        if emphasis is None:
            side.emphasis.DeepCopy(_empty())
            side.markers.DeepCopy(_empty())
            return
        start, end = points[emphasis], ends[emphasis]
        pair = np.vstack([start, end])
        if np.array_equal(start, end):
            side.emphasis.DeepCopy(_empty())
        else:
            side.emphasis.DeepCopy(pv.lines_from_points(pair).tube(radius=_EMPHASIS_RADIUS_MM, n_sides=12))
        side.markers.DeepCopy(
            _balls(start[None, :], _VERTEX_MARKER_RADIUS_MM).merge(_balls(end[None, :], _END_MARKER_RADIUS_MM))
        )

    def _update_text(self, frame: ComparisonFrame) -> None:
        old, new = self._sides
        total = len(frame.points)
        shown_old = len(lines_to_draw(np.ones(total, dtype=bool), frame.old_emphasis, self._max_lines))
        shown_new = len(lines_to_draw(~frame.no_value_mask, frame.new_emphasis, self._max_lines))
        drawn = "lines drawn: {} of {} (thick: the deepest)"
        old.text.SetText(
            2,
            "\n".join(
                [
                    _SIDE_TITLES[0],
                    f"contact_depth = {frame.old_depth_mm:.2f} mm",
                    drawn.format(shown_old + (frame.old_emphasis is not None), total),
                    *instruction_lines(frame.instruction),
                ]
            ),
        )
        new_value = "no value" if np.isnan(frame.new_depth_mm) else f"{frame.new_depth_mm:.2f} mm"
        lines = [
            _SIDE_TITLES[1],
            f"contact_depth_along_normal = {new_value}",
            drawn.format(shown_new + (frame.new_emphasis is not None), total),
            f"lines with no value: {frame.n_no_value}, stopped early: {frame.n_incomplete}",
        ]
        if frame.implausible:
            lines.append("IMPLAUSIBLE GEOMETRY:")
            lines.extend(reason_text(reason) for reason in frame.reasons)
        new.text.SetText(2, "\n".join(lines))
        new.text.GetTextProperty().SetColor(*pv.Color(_FLAG_COLOR if frame.implausible else _TEXT_COLOR).float_rgb)

    # ------------------------------------------------------------------
    # Controls
    # ------------------------------------------------------------------

    def set_depth_max(self, depth_max_mm: float) -> None:
        """Set the top of the colour scale, for both sides."""
        self._clim = self._checked_clim(depth_max_mm)
        for side in self._sides:
            side.actors["patch"].mapper.scalar_range = self._clim
        self.render()

    def set_lines_visible(self, visible: bool) -> None:
        """Show or hide every line, marker and the arrow."""
        self._lines_visible = bool(visible)
        self._draw_lines()
        self.render()

    def set_max_lines(self, max_lines: int) -> None:
        """Cap the thin lines per side.  Emphasised lines and no-value lines always stay."""
        if max_lines < 1:
            raise ValueError(f"max_lines must be at least 1, got {max_lines}.")
        self._max_lines = int(max_lines)
        self._draw_lines()
        if self._frame is not None:
            self._update_text(self._frame)
        self.render()

    def set_hand_opacity(self, opacity: float) -> None:
        """Set the hand's opacity, 0 to 1, on both sides."""
        self._hand_opacity = float(opacity)
        for side in self._sides:
            side.actors["hand"].GetProperty().SetOpacity(self._hand_opacity)
        self.render()

    def set_scan_opacity(self, opacity: float) -> None:
        """Set the scan's opacity, 0 to 1, on both sides."""
        self._scan_opacity = float(opacity)
        for side in self._sides:
            side.actors["scan"].GetProperty().SetOpacity(self._scan_opacity)
        self.render()

    # ------------------------------------------------------------------
    # Camera
    # ------------------------------------------------------------------

    def _target_and_scale(self) -> Tuple[np.ndarray, float]:
        frame = self._frame
        if frame is None:
            raise RuntimeError("A frame must be drawn before the camera is framed on it.")
        if frame.new_emphasis is not None:
            target = 0.5 * (frame.points[frame.new_emphasis] + frame.new_ends[frame.new_emphasis])
        elif frame.old_emphasis is not None:
            target = 0.5 * (frame.points[frame.old_emphasis] + frame.old_ends[frame.old_emphasis])
        else:
            target = frame.hand_vertices.mean(axis=0)
        if len(frame.points) == 0:
            return target, _NO_CONTACT_HALF_HEIGHT_MM
        # Half height holding the patch's width in a view a little narrower than tall, and
        # the deepest line.  Whole-arm framing would leave the lines a few pixels long.
        patch_extent = float((frame.points.max(axis=0) - frame.points.min(axis=0)).max())
        depth = float(np.nanmax(np.abs(frame.old_field_mm)))
        if frame.new_emphasis is not None:
            depth = max(depth, float(frame.new_field_mm[frame.new_emphasis]))
        half_height = max(0.7 * patch_extent + 0.75 * depth, 0.5 * depth + _ARROW_LENGTH_MM + 5.0)
        return target, float(np.clip(half_height, 25.0, 110.0))

    def _scan_long_axis(self, normal: np.ndarray) -> np.ndarray:
        """The scan's direction of largest spread, made perpendicular to the normal."""
        vertices = np.asarray(self._block.forearm_mesh(self._forearm_key).vertices)
        centred = vertices - vertices.mean(axis=0)
        _, vectors = np.linalg.eigh(centred.T @ centred)
        axis = vectors[:, -1]
        axis = axis - float((axis * normal).sum()) * normal
        return axis / np.sqrt((axis * axis).sum())

    def view_along_arm(self) -> None:
        """Look along the arm, the normal upwards: lines and overlap read directly."""
        frame = self._frame
        target, scale = self._target_and_scale()
        axis = self._scan_long_axis(frame.mean_normal)
        pitch = 0.3  # A look down, so the coloured patch and the lines both read.
        direction = np.cos(pitch) * axis + np.sin(pitch) * frame.mean_normal
        self._place_camera(target, direction, frame.mean_normal, scale)

    def view_from_normal(self) -> None:
        """Look down the mean normal at the skin: the colour field reads directly."""
        frame = self._frame
        target, scale = self._target_and_scale()
        self._place_camera(target, frame.mean_normal, self._scan_long_axis(frame.mean_normal), scale)

    def _place_camera(self, target: np.ndarray, direction: np.ndarray, up: np.ndarray, scale: float) -> None:
        camera = self._camera
        camera.parallel_projection = True
        camera.focal_point = tuple(target)
        camera.position = tuple(target + 800.0 * direction)
        camera.up = tuple(up)
        camera.parallel_scale = scale
        self.render()

    @property
    def camera(self) -> pv.Camera:
        """The one camera both views share."""
        return self._camera

    def render(self) -> None:
        """Reset the clipping range of both views, then render."""
        for renderer in self._plotter.renderers:
            renderer.ResetCameraClippingRange()
        self._plotter.render()
