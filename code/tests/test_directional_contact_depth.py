"""Known-answer tests for the depth along the forearm's mean normal.

Skin is a surface near z = -500 (so its normal faces a camera at the origin);
hand solids are synthetic, so each touched vertex's reading has a known answer.
"""

from __future__ import annotations

import numpy as np
import pytest

o3d = pytest.importorskip("open3d", reason="Open3D is required for contact geometry tests")

from preprocessing.motion_analysis.tactile_quantification.model.contact_depth_field import (  # noqa: E402
    signed_contact_depth_mm,
)
from preprocessing.motion_analysis.tactile_quantification.model.directional_contact_depth import (  # noqa: E402
    MAX_HAND_GAP_MM,
    REASON_DEPTH_PAST_LIMIT,
    REASON_FINGER_UNDER_SKIN,
    REASON_POSE_JUMP,
    depth_along_direction_mm,
    forearm_mean_normal,
    implausible_geometry_reasons,
    forearm_vertices_in_line_with_hand,
    max_vertex_step_mm,
)

SKIN_Z = -500.0
UP = np.array([0.0, 0.0, 1.0])  # towards the camera at the origin
TOLERANCE_MM = 1e-3


def _box(x, y, z):
    """An outward-wound box spanning the three ``(low, high)`` ranges."""
    mesh = o3d.geometry.TriangleMesh.create_box(x[1] - x[0], y[1] - y[0], z[1] - z[0])
    mesh.translate((x[0], y[0], z[0]))
    return mesh


def _slab(z_low, z_high, half=40.0):
    return _box((-half, half), (-half, half), (SKIN_Z + z_low, SKIN_Z + z_high))


def _skin_points(half=20, step=5.0):
    xs = np.arange(-half, half + 1, step)
    x, y = np.meshgrid(xs, xs, indexing="ij")
    return np.c_[x.ravel(), y.ravel(), np.full(x.size, SKIN_Z)]


def _skin_mesh(half=30.0, divisions=30):
    """A flat skin plate whose triangles face +z."""
    xs = np.linspace(-half, half, divisions + 1)
    x, y = np.meshgrid(xs, xs, indexing="ij")
    vertices = np.c_[x.ravel(), y.ravel(), np.full(x.size, SKIN_Z)]
    triangles = []
    for i in range(divisions):
        for j in range(divisions):
            a = i * (divisions + 1) + j
            b, c, d = a + divisions + 1, a + 1, a + divisions + 2
            triangles += [[a, b, c], [c, b, d]]
    return o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(vertices), o3d.utility.Vector3iVector(np.array(triangles))
    )


def _finger(c, radius=8.0):
    """A horizontal cylinder along x, its axis ``c`` mm behind the skin."""
    mesh = o3d.geometry.TriangleMesh.create_cylinder(radius=radius, height=40, resolution=48, split=20)
    mesh.rotate(o3d.geometry.get_rotation_matrix_from_xyz((0, np.pi / 2, 0)), center=(0, 0, 0))
    mesh.translate((0, 0, SKIN_Z - c))
    return mesh


# --- Mean normal ------------------------------------------------------------


def test_mean_normal_of_flat_plate_is_unit_and_faces_camera():
    np.testing.assert_allclose(forearm_mean_normal(_skin_mesh()), UP, atol=1e-9)


def test_mean_normal_is_of_all_vertices_not_a_crop():
    # Half flat, half at 45 degrees: the mean lies between the two, tilted.
    mesh = _skin_mesh()
    vertices = np.asarray(mesh.vertices)
    bent = vertices[:, 0] > 0
    vertices[bent, 2] -= vertices[bent, 0]
    normal = forearm_mean_normal(mesh)
    assert normal[0] > 0.1 and normal[2] > 0.5
    assert float((normal * normal).sum()) == pytest.approx(1.0)


def test_mean_normal_ignores_and_keeps_stored_normals():
    mesh = _skin_mesh()
    mesh.vertex_normals = o3d.utility.Vector3dVector(np.tile([0.0, 0.0, -1.0], (len(mesh.vertices), 1)))
    np.testing.assert_allclose(forearm_mean_normal(mesh), UP, atol=1e-9)
    np.testing.assert_array_equal(np.asarray(mesh.vertex_normals)[0], [0.0, 0.0, -1.0])


def test_mean_normal_raises_when_not_facing_camera():
    mesh = _skin_mesh()
    mesh.triangles = o3d.utility.Vector3iVector(np.asarray(mesh.triangles)[:, ::-1])
    with pytest.raises(ValueError, match="does not face the camera"):
        forearm_mean_normal(mesh)


def test_mean_normal_raises_on_non_finite_vertices():
    mesh = _skin_mesh()
    np.asarray(mesh.vertices)[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        forearm_mean_normal(mesh)


# --- Known answers ----------------------------------------------------------


@pytest.mark.parametrize("push", [1.0, 5.0, 12.0, 30.0])
def test_plate_pushed_in_reads_the_push(push):
    points = _skin_points()
    result = depth_along_direction_mm(_slab(-push, 20.0), points, UP)
    np.testing.assert_allclose(result.depth_mm, push, atol=TOLERANCE_MM)
    assert result.max_depth_mm == pytest.approx(push, abs=TOLERANCE_MM)
    assert (result.n_no_value, result.n_incomplete) == (0, 0)
    assert result.hand_top_behind_skin_mm == 0.0


@pytest.mark.parametrize("push", [2.0, 15.0])
def test_box_pushed_in_reads_push_inside_and_no_value_outside(push):
    points = np.array([[0.0, 0.0, SKIN_Z], [4.0, 4.0, SKIN_Z], [50.0, 0.0, SKIN_Z]])
    box = _box((-5, 5), (-5, 5), (SKIN_Z - push, SKIN_Z + 10))
    result = depth_along_direction_mm(box, points, UP)
    np.testing.assert_allclose(result.depth_mm[:2], push, atol=TOLERANCE_MM)
    assert np.isnan(result.depth_mm[2])
    assert result.n_no_value == 1


def test_slope_reads_distance_along_the_direction_not_the_nearest_surface():
    # A big box tilted 45 degrees about y: its underside is z = SKIN - x, so the depth
    # along z is x while the nearest surface would be closer by a factor of cos(45).
    wedge = _box((-100, 100), (-40, 40), (0, 50))
    wedge.rotate(o3d.geometry.get_rotation_matrix_from_xyz((0, np.pi / 4, 0)), center=(0, 0, 0))
    wedge.translate((0, 0, SKIN_Z))
    xs = np.array([5.0, 10.0, 25.0])
    points = np.c_[xs, np.zeros(3), np.full(3, SKIN_Z)]
    np.testing.assert_allclose(depth_along_direction_mm(wedge, points, UP).depth_mm, xs, atol=TOLERANCE_MM)


def test_open_shell_top_only_has_no_value_and_is_counted():
    box = _box((-5, 5), (-5, 5), (SKIN_Z - 8, SKIN_Z - 3))
    triangles = np.asarray(box.triangles)
    v = np.asarray(box.vertices)
    keep = [i for i, t in enumerate(triangles) if not np.allclose(v[t, 2], SKIN_Z - 8)]
    box.triangles = o3d.utility.Vector3iVector(triangles[keep])
    result = depth_along_direction_mm(box, np.array([[0.0, 0.0, SKIN_Z]]), UP)
    assert np.isnan(result.depth_mm[0])
    assert result.n_no_value == 1
    assert np.isnan(result.max_depth_mm)


def test_open_shell_line_through_a_hole_has_no_value():
    box = _box((-5, 5), (-5, 5), (SKIN_Z - 8, SKIN_Z + 8))
    triangles = np.asarray(box.triangles)
    v = np.asarray(box.vertices)
    keep = [i for i, t in enumerate(triangles) if not (np.ptp(v[t, 2]) == 0)]
    box.triangles = o3d.utility.Vector3iVector(triangles[keep])  # a tube, open at both ends
    result = depth_along_direction_mm(box, np.array([[0.0, 0.0, SKIN_Z]]), UP)
    assert np.isnan(result.depth_mm[0])


def test_open_shell_missing_only_the_entry_still_reads_the_leaving_surface():
    box = _box((-5, 5), (-5, 5), (SKIN_Z - 8, SKIN_Z + 8))
    triangles = np.asarray(box.triangles)
    v = np.asarray(box.vertices)
    keep = [i for i, t in enumerate(triangles) if not np.allclose(v[t, 2], SKIN_Z + 8)]
    box.triangles = o3d.utility.Vector3iVector(triangles[keep])
    result = depth_along_direction_mm(box, np.array([[0.0, 0.0, SKIN_Z + 20]]), UP)
    assert result.depth_mm[0] == pytest.approx(28.0, abs=TOLERANCE_MM)


def test_vertex_inside_a_solid_and_vertex_above_one():
    box = _box((-5, 5), (-5, 5), (SKIN_Z - 6, SKIN_Z + 4))
    points = np.array([[0.0, 0.0, SKIN_Z], [0.0, 0.0, SKIN_Z + 7]])
    result = depth_along_direction_mm(box, points, UP)
    np.testing.assert_allclose(result.depth_mm, [6.0, 13.0], atol=TOLERANCE_MM)


def test_deepest_line_reports_how_far_behind_the_skin_the_hand_top_is():
    above_skin_top = depth_along_direction_mm(_slab(-6, 4), _skin_points(), UP)
    assert above_skin_top.hand_top_behind_skin_mm == 0.0
    sunk = depth_along_direction_mm(_slab(-9, -3), _skin_points(), UP)
    assert sunk.hand_top_behind_skin_mm == pytest.approx(3.0, abs=TOLERANCE_MM)
    assert sunk.max_depth_mm == pytest.approx(9.0, abs=TOLERANCE_MM)


# --- Two solids and the gap -------------------------------------------------


def _two_solids(gap, first_low=-6.0, second_thickness=4.0):
    near = _slab(first_low, 3.0)
    far = _slab(first_low - gap - second_thickness, first_low - gap)
    return near + far


@pytest.mark.parametrize("gap", [0.5, 3.0, MAX_HAND_GAP_MM - 0.01])
def test_second_solid_within_gap_counts(gap):
    result = depth_along_direction_mm(_two_solids(gap), _skin_points(), UP)
    np.testing.assert_allclose(result.depth_mm, 6.0 + gap + 4.0, atol=TOLERANCE_MM)


@pytest.mark.parametrize("gap", [MAX_HAND_GAP_MM + 0.01, 10.0, 80.0])
def test_body_beyond_gap_does_not_count(gap):
    result = depth_along_direction_mm(_two_solids(gap), _skin_points(), UP)
    np.testing.assert_allclose(result.depth_mm, 6.0, atol=TOLERANCE_MM)
    assert result.n_incomplete == 0


def test_gap_is_a_parameter():
    points = _skin_points()
    assert depth_along_direction_mm(_two_solids(8.0), points, UP, max_hand_gap_mm=10.0).max_depth_mm == (
        pytest.approx(18.0, abs=TOLERANCE_MM)
    )
    assert depth_along_direction_mm(_two_solids(8.0), points, UP, max_hand_gap_mm=2.0).max_depth_mm == (
        pytest.approx(6.0, abs=TOLERANCE_MM)
    )


def test_later_solid_with_no_leaving_surface_ends_at_last_complete_and_is_counted():
    far = _slab(-13, -9)
    triangles = np.asarray(far.triangles)
    v = np.asarray(far.vertices)
    keep = [i for i, t in enumerate(triangles) if not np.allclose(v[t, 2], SKIN_Z - 13)]
    far.triangles = o3d.utility.Vector3iVector(triangles[keep])
    result = depth_along_direction_mm(_slab(-6, 3) + far, _skin_points(), UP)
    np.testing.assert_allclose(result.depth_mm, 6.0, atol=TOLERANCE_MM)
    assert result.n_incomplete == len(result.depth_mm)
    assert result.n_no_value == 0


def test_lone_leaving_surface_beyond_gap_ends_the_search_and_is_counted():
    far = _slab(-60, -40)
    triangles = np.asarray(far.triangles)
    v = np.asarray(far.vertices)
    keep = [i for i, t in enumerate(triangles) if not np.allclose(v[t, 2], SKIN_Z - 40)]
    far.triangles = o3d.utility.Vector3iVector(triangles[keep])
    result = depth_along_direction_mm(_slab(-6, 3) + far, _skin_points(), UP)
    np.testing.assert_allclose(result.depth_mm, 6.0, atol=TOLERANCE_MM)
    assert result.n_incomplete == len(result.depth_mm)


def test_overlapping_solids_count_as_one():
    result = depth_along_direction_mm(_slab(-6, 3) + _slab(-11, -2, half=30.0), _skin_points(), UP)
    np.testing.assert_allclose(result.depth_mm, 11.0, atol=TOLERANCE_MM)
    assert result.n_incomplete == 0


# --- Synthetic cases from the session (sunk_finger.py, tap_on_cylinder.py) --


def test_shallow_finger_reads_its_underside_where_nearest_surface_flattens():
    skin = _skin_mesh()
    frame = signed_contact_depth_mm(_finger(6.0), skin)
    result = depth_along_direction_mm(_finger(6.0), frame.points, UP)
    y = frame.points[:, 1]
    # Underside on each line: axis 6 mm behind the skin, plus the half chord.  Lines
    # in the plane of the cylinder's end caps graze them, and may have no value.
    within = np.abs(frame.points[:, 0]) < 19.9
    assert within.sum() > 0 and np.isfinite(result.depth_mm[within]).all()
    expected = 6.0 + np.sqrt(64.0 - y * y)
    np.testing.assert_allclose(result.depth_mm[within], expected[within], atol=0.05)
    assert result.max_depth_mm == pytest.approx(14.0, abs=0.05)
    assert frame.max_penetration_depth_mm < 2.1  # the sphere measure: 8 - 6


@pytest.mark.parametrize("c", [12.0, 20.0])
def test_fully_sunk_finger_has_no_patch_but_its_line_reports_under_skin(c):
    assert signed_contact_depth_mm(_finger(c), _skin_mesh()) is None
    result = depth_along_direction_mm(_finger(c), np.array([[0.0, 0.0, SKIN_Z]]), UP)
    assert result.hand_top_behind_skin_mm == pytest.approx(c - 8.0, abs=0.05)
    reasons = implausible_geometry_reasons(
        max_depth_mm=result.max_depth_mm,
        hand_top_behind_skin_mm=result.hand_top_behind_skin_mm,
        vertex_step_mm=None,
    )
    assert REASON_FINGER_UNDER_SKIN in reasons


def test_vertices_in_line_with_a_hand_wholly_behind_the_skin():
    # No skin vertex lies inside this hand's axis-aligned box, and some still lie over it.
    finger = _box((-5, 5), (-5, 5), (SKIN_Z - 30, SKIN_Z - 20))
    skin = np.asarray(_skin_mesh().vertices)
    in_line = forearm_vertices_in_line_with_hand(skin, np.asarray(finger.vertices), UP)
    assert 0 < len(in_line) < len(skin)
    np.testing.assert_array_less(np.abs(in_line[:, :2]).max(axis=0), 7.1 + 1e-9)
    assert (np.sqrt((in_line[:, :2] ** 2).sum(axis=1)) <= np.sqrt(50.0) + 1e-9).all()


def test_shallow_finger_and_thumb_far_behind_ignores_the_thumb():
    hand = _finger(4.0) + _finger(80.0)
    frame = signed_contact_depth_mm(hand, _skin_mesh())
    result = depth_along_direction_mm(hand, frame.points, UP)
    assert result.max_depth_mm == pytest.approx(12.0, abs=0.05)


@pytest.mark.parametrize("theta", [0.0, 30.0, 60.0])
def test_tap_on_cylinder_reads_the_sphere_underside_on_each_line(theta):
    # A half cylinder of skin (R = 8) touched by a sphere (r = 8) overlapping 1 mm
    # along the local surface normal, at angle theta from the mean normal.
    radius = 8.0
    phi = np.radians(np.arange(-90.0, 90.01, 3.0))
    ys = np.arange(-15.0, 15.01, 1.0)
    p, q = np.meshgrid(phi, ys, indexing="ij")
    points = np.c_[radius * np.sin(p).ravel(), q.ravel(), SKIN_Z + radius * np.cos(p).ravel()]
    t = np.radians(theta)
    centre = np.array([(2 * radius - 1.0) * np.sin(t), 0.0, SKIN_Z + (2 * radius - 1.0) * np.cos(t)])
    sphere = o3d.geometry.TriangleMesh.create_sphere(radius=radius, resolution=80)
    sphere.translate(centre)

    relative = points - centre
    lateral2 = relative[:, 0] ** 2 + relative[:, 1] ** 2
    inside = relative[:, 0] ** 2 + relative[:, 1] ** 2 + relative[:, 2] ** 2 < (radius - 0.1) ** 2
    assert inside.sum() > 0
    points, relative, lateral2 = points[inside], relative[inside], lateral2[inside]

    result = depth_along_direction_mm(sphere, points, UP)
    expected = relative[:, 2] + np.sqrt(radius**2 - lateral2)
    np.testing.assert_allclose(result.depth_mm, expected, atol=0.1)
    if theta == 60.0:  # An oblique contact reads past its 1 mm overlap: reported, by design.
        assert result.max_depth_mm > 1.5


# --- Failures and flags -----------------------------------------------------


def test_inverted_hand_winding_raises():
    box = _slab(-5, 5)
    box.triangles = o3d.utility.Vector3iVector(np.asarray(box.triangles)[:, ::-1])
    with pytest.raises(ValueError, match="winding is inverted"):
        depth_along_direction_mm(box, _skin_points(), UP)


@pytest.mark.parametrize(
    "points, direction, match",
    [
        (np.array([[np.nan, 0.0, 0.0]]), UP, "non-finite"),
        (np.empty((0, 3)), UP, "N > 0"),
        (np.zeros((1, 3)), UP * 2, "unit vector"),
        (np.zeros((1, 3)), np.array([np.nan, 0.0, 1.0]), "finite 3-vector"),
    ],
)
def test_bad_query_raises(points, direction, match):
    with pytest.raises(ValueError, match=match):
        depth_along_direction_mm(_slab(-5, 5), points, direction)


def test_non_finite_hand_raises():
    box = _slab(-5, 5)
    np.asarray(box.vertices)[0, 0] = np.inf
    with pytest.raises(ValueError, match="non-finite"):
        depth_along_direction_mm(box, _skin_points(), UP)


def test_each_flag_reason_at_its_limit():
    def reasons(depth=0.0, top=0.0, step=None):
        return implausible_geometry_reasons(max_depth_mm=depth, hand_top_behind_skin_mm=top, vertex_step_mm=step)

    assert reasons(depth=10.0, top=2.0, step=20.0) == ()
    assert reasons(top=2.01) == (REASON_FINGER_UNDER_SKIN,)
    assert reasons(step=20.01) == (REASON_POSE_JUMP,)
    assert reasons(depth=40.01) == (REASON_DEPTH_PAST_LIMIT,)
    assert reasons(depth=564.0, top=3.0, step=72.0) == (
        REASON_FINGER_UNDER_SKIN,
        REASON_POSE_JUMP,
        REASON_DEPTH_PAST_LIMIT,
    )
    assert reasons(depth=float("nan"), top=float("nan")) == ()


def test_deep_reading_flags_and_does_not_raise():
    result = depth_along_direction_mm(_slab(-60, 5), _skin_points(), UP)
    assert result.max_depth_mm == pytest.approx(60.0, abs=TOLERANCE_MM)


def test_vertex_step_is_the_largest_move():
    a = np.zeros((3, 3))
    b = a.copy()
    b[2] = [3.0, 4.0, 0.0]
    assert max_vertex_step_mm(a, b) == pytest.approx(5.0)
    with pytest.raises(ValueError, match="changed shape"):
        max_vertex_step_mm(a, b[:2])
    b[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        max_vertex_step_mm(a, b)
