"""The non-GUI half of the old-versus-new depth viewer.

Skin is a plate at z = -500 facing a camera at the origin; the hand is a box through it,
so each stored value and each line has a known answer.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

o3d = pytest.importorskip("open3d", reason="Open3D is required for contact geometry tests")

from scipy.spatial import cKDTree  # noqa: E402

from preprocessing.motion_analysis.tactile_quantification.model.contact_depth_comparison import (  # noqa: E402
    FIELD_COLUMNS,
    FRAME_COLUMNS,
    INSTRUCTION_COLUMNS,
    ComparisonBlock,
    StoredDepthMismatch,
    check_instruction_table,
    check_stored_block,
    first_contact_frame,
    frame_readout_lines,
    instruction_at,
    instruction_lines,
    lines_to_draw,
    match_points_to_scan,
    nearest_hand_surface_points,
    no_value_dashes,
    parse_reasons,
    reason_text,
)
from preprocessing.motion_analysis.tactile_quantification.model.contact_depth_field import (  # noqa: E402
    signed_contact_depth_mm,
)
from preprocessing.motion_analysis.tactile_quantification.model.directional_contact_depth import (  # noqa: E402
    REASON_DEPTH_PAST_LIMIT,
    REASON_POSE_JUMP,
    depth_along_direction_mm,
    forearm_mean_normal,
)

SKIN_Z = -500.0
BOX_BOTTOM_Z = -520.0  # 20 mm behind the skin
UP = np.array([0.0, 0.0, 1.0])


def plate(half_width: float = 40.0, step: float = 2.0, z: float = SKIN_Z) -> o3d.geometry.TriangleMesh:
    """A flat skin, wound towards the camera at the origin."""
    axis = np.arange(-half_width, half_width + step, step)
    grid_x, grid_y = np.meshgrid(axis, axis, indexing="ij")
    vertices = np.column_stack([grid_x.ravel(), grid_y.ravel(), np.full(grid_x.size, z)])
    n = len(axis)
    triangles = []
    for i in range(n - 1):
        for j in range(n - 1):
            a, b, c, d = i * n + j, (i + 1) * n + j, (i + 1) * n + j + 1, i * n + j + 1
            triangles += [[a, b, c], [a, c, d]]
    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(vertices), o3d.utility.Vector3iVector(np.array(triangles))
    )
    mesh.compute_vertex_normals()
    return mesh


def box_hand(top_z: float = -490.0, bottom_z: float = BOX_BOTTOM_Z, half: float = 11.0) -> o3d.geometry.TriangleMesh:
    """A closed, outward-wound box, plus a small one clear of the skin.

    The small box widens the hand's bounding box past the touched vertices: a crop holding
    only touched vertices is what ``signed_contact_depth_mm`` refuses as inverted winding.
    """
    mesh = o3d.geometry.TriangleMesh.create_box(2 * half, 2 * half, top_z - bottom_z)
    mesh.translate(np.array([-half, -half, bottom_z]))
    aside = o3d.geometry.TriangleMesh.create_box(5.0, 5.0, 5.0)
    aside.translate(np.array([25.0, 0.0, top_z + 2.0]))
    return mesh + aside


def far_hand() -> o3d.geometry.TriangleMesh:
    """A box well in front of the skin: no contact."""
    return box_hand(top_z=-300.0, bottom_z=-320.0)


def stored_tables(hands, skin, *, reasons=None):
    """Write the stage's values for a list of hands, through the stage's own functions."""
    normal = forearm_mean_normal(skin)
    rows, field = [], []
    for index, hand in enumerate(hands):
        result = signed_contact_depth_mm(hand, skin, frame_index=index, time_s=index / 30.0)
        row = {
            "frame_index": index,
            "time": index / 30.0,
            "contact_detected": 0,
            "contact_depth": 0.0,
            "contact_area": 0.0,
            "contact_depth_along_normal": 0.0,
            "contact_depth_along_normal_no_value_count": 0,
            "contact_depth_along_normal_incomplete_count": 0,
            "implausible_geometry": 0,
            "implausible_geometry_reasons": np.nan,
        }
        if result is not None:
            along = depth_along_direction_mm(hand, result.points, normal)
            row.update(
                contact_detected=1,
                contact_depth=result.max_penetration_depth_mm,
                contact_area=result.total_area_mm2,
                contact_depth_along_normal=along.max_depth_mm,
                contact_depth_along_normal_no_value_count=along.n_no_value,
                contact_depth_along_normal_incomplete_count=along.n_incomplete,
            )
            field.append(
                pd.DataFrame(
                    {
                        "frame_index": np.full(len(result.points), index, dtype=np.int32),
                        "x": result.points[:, 0].astype(np.float32),
                        "y": result.points[:, 1].astype(np.float32),
                        "z": result.points[:, 2].astype(np.float32),
                        "signed_depth_mm": result.signed_depth_mm,
                        "depth_along_normal_mm": along.depth_mm,
                    }
                )
            )
        rows.append(row)
    for index, text in (reasons or {}).items():
        rows[index]["implausible_geometry"] = 1
        rows[index]["implausible_geometry_reasons"] = text
    return pd.DataFrame(rows)[list(FRAME_COLUMNS)], pd.concat(field, ignore_index=True)[list(FIELD_COLUMNS)]


@pytest.fixture()
def tables():
    return stored_tables([far_hand(), box_hand(), box_hand()], plate())


STROKE = {
    "type_metadata": "stroke",
    "speed_metadata": "24.0",
    "contact_area_metadata": "one finger tip",
    "force_metadata": "light",
}


def instruction_table(trial_of_frame) -> pd.DataFrame:
    """One row per frame; a frame's trial number, 0 = outside any trial, as stored."""
    rows = []
    for trial in trial_of_frame:
        values = STROKE if trial else dict.fromkeys(INSTRUCTION_COLUMNS, np.nan)
        rows.append({"trial_on": str(int(bool(trial))), "trial_id": str(trial), **values})
    return pd.DataFrame(rows)


def make_block(rows, field, hands, skin=None):
    skin = plate() if skin is None else skin
    return ComparisonBlock(
        rows, field, {0: skin}, lambda i: hands[i], instructions=instruction_table([0] * len(rows)), label="test block"
    )


# --- Lines -------------------------------------------------------------------


def test_nearest_points_are_on_the_nearest_face():
    points = np.array([[0.0, 0.0, -495.0]])  # 5 mm below the box's top, 11 from its sides
    end = nearest_hand_surface_points(box_hand(), points)
    np.testing.assert_allclose(end, [[0.0, 0.0, -490.0]], atol=1e-3)


def test_nearest_points_refuse_empty_input():
    with pytest.raises(ValueError, match="points must be"):
        nearest_hand_surface_points(box_hand(), np.empty((0, 3)))
    with pytest.raises(ValueError, match="no triangles"):
        nearest_hand_surface_points(o3d.geometry.TriangleMesh(), np.zeros((1, 3)))


def test_no_value_dashes_run_behind_the_skin():
    starts, ends = no_value_dashes(np.array([[1.0, 2.0, -500.0]]), UP, length_mm=8.0, dash_mm=2.0)
    assert len(starts) == 2
    np.testing.assert_allclose(starts[:, 2], [-500.0, -504.0])
    np.testing.assert_allclose(ends[:, 2], [-502.0, -506.0])
    np.testing.assert_allclose(starts[:, :2], [[1.0, 2.0]] * 2)


def test_no_value_dashes_with_no_vertex_is_empty():
    starts, ends = no_value_dashes(np.empty((0, 3)), UP)
    assert starts.shape == (0, 3) and ends.shape == (0, 3)


def test_lines_to_draw_keeps_to_the_cap_and_leaves_out_the_emphasised():
    usable = np.ones(1000, dtype=bool)
    drawn = lines_to_draw(usable, 0, 100)
    assert len(drawn) <= 100 and 0 not in drawn
    assert np.array_equal(lines_to_draw(np.ones(5, dtype=bool), 2, 300), [0, 1, 3, 4])


def test_lines_to_draw_leaves_out_unusable_and_refuses_a_zero_cap():
    assert np.array_equal(lines_to_draw(np.array([True, False, True]), None, 10), [0, 2])
    assert len(lines_to_draw(np.zeros(3, dtype=bool), None, 10)) == 0
    with pytest.raises(ValueError, match="at least 1"):
        lines_to_draw(np.ones(3, dtype=bool), None, 0)


def test_match_points_recovers_ids_from_float32_positions():
    vertices = np.asarray(plate().vertices)
    ids = np.array([5, 17, 200])
    found = match_points_to_scan(vertices[ids].astype(np.float32), cKDTree(vertices))
    assert np.array_equal(found, ids)


def test_match_points_refuses_a_point_off_the_scan():
    vertices = np.asarray(plate().vertices)
    with pytest.raises(StoredDepthMismatch, match="not measured on this forearm scan"):
        match_points_to_scan(vertices[:1] + 0.5, cKDTree(vertices))


# --- Reasons -----------------------------------------------------------------


@pytest.mark.parametrize("cell", ["", np.nan, None])
def test_parse_reasons_empty(cell):
    assert parse_reasons(cell) == ()


def test_parse_reasons_splits():
    assert parse_reasons(f"{REASON_POSE_JUMP};{REASON_DEPTH_PAST_LIMIT}") == (
        REASON_POSE_JUMP,
        REASON_DEPTH_PAST_LIMIT,
    )


def test_reason_text_is_clear_and_refuses_unknown():
    assert "40 mm" in reason_text(REASON_DEPTH_PAST_LIMIT)
    with pytest.raises(ValueError, match="Unknown"):
        reason_text("nonsense")


# --- The check on load -------------------------------------------------------


def test_check_passes_on_consistent_tables(tables):
    check_stored_block(*tables, label="x")


def test_check_refuses_a_wrong_old_depth(tables):
    rows, field = tables
    rows.loc[1, "contact_depth"] += 0.5
    with pytest.raises(StoredDepthMismatch, match="contact_depth differs"):
        check_stored_block(rows, field, label="x")


def test_check_refuses_a_wrong_new_depth(tables):
    rows, field = tables
    rows.loc[2, "contact_depth_along_normal"] += 0.5
    with pytest.raises(StoredDepthMismatch, match="contact_depth_along_normal differs"):
        check_stored_block(rows, field, label="x")


def test_check_refuses_a_wrong_no_value_count(tables):
    rows, field = tables
    rows.loc[1, "contact_depth_along_normal_no_value_count"] = 3
    with pytest.raises(StoredDepthMismatch, match="no-value count"):
        check_stored_block(rows, field, label="x")


def test_check_accepts_no_value_lines_counted_as_such(tables):
    rows, field = tables
    first = field.index[field["frame_index"] == 1][0]
    # Not the deepest: all box lines read the same, so the frame's maximum is unchanged.
    field.loc[first, "depth_along_normal_mm"] = np.nan
    rows.loc[1, "contact_depth_along_normal_no_value_count"] = 1
    check_stored_block(rows, field, label="x")


def test_check_refuses_contact_without_field(tables):
    rows, field = tables
    with pytest.raises(StoredDepthMismatch, match="contact flag"):
        check_stored_block(rows, field[field["frame_index"] != 2], label="x")


def test_check_refuses_depth_without_contact(tables):
    rows, field = tables
    rows.loc[0, "contact_depth"] = 1.0
    with pytest.raises(StoredDepthMismatch, match="no contact holds a non-zero depth"):
        check_stored_block(rows, field, label="x")


def test_check_refuses_frames_out_of_order(tables):
    rows, field = tables
    with pytest.raises(StoredDepthMismatch, match="frame_index"):
        check_stored_block(rows.iloc[::-1], field, label="x")


def test_check_refuses_a_flag_without_reasons(tables):
    rows, field = tables
    rows.loc[1, "implausible_geometry"] = 1
    with pytest.raises(StoredDepthMismatch, match="reasons disagree"):
        check_stored_block(rows, field, label="x")


def test_check_refuses_an_unknown_reason(tables):
    rows, field = tables
    rows["implausible_geometry_reasons"] = rows["implausible_geometry_reasons"].astype(object)
    rows.loc[1, "implausible_geometry"] = 1
    rows.loc[1, "implausible_geometry_reasons"] = "nonsense"
    with pytest.raises(ValueError, match="Unknown"):
        check_stored_block(rows, field, label="x")


def test_check_refuses_a_table_written_before_the_new_depth(tables):
    rows, field = tables
    with pytest.raises(StoredDepthMismatch, match="depth_along_normal_mm"):
        check_stored_block(rows, field.drop(columns="depth_along_normal_mm"), label="x")


# --- A frame -----------------------------------------------------------------


def test_block_refuses_stored_tables_that_disagree(tables):
    rows, field = tables
    rows.loc[1, "contact_depth"] += 1.0
    with pytest.raises(StoredDepthMismatch):
        make_block(rows, field, [far_hand(), box_hand(), box_hand()])


def test_block_refuses_a_scan_set_without_frame_zero(tables):
    rows, field = tables
    with pytest.raises(ValueError, match="frame 0"):
        ComparisonBlock(
            rows, field, {5: plate()}, lambda i: box_hand(), instructions=instruction_table([0] * len(rows)), label="x"
        )


def test_frame_prints_stored_values_and_draws_measured_lines(tables):
    rows, field = tables
    block = make_block(rows, field, [far_hand(), box_hand(), box_hand()])
    frame = block.frame(1)

    assert frame.contact
    assert frame.old_depth_mm == rows.loc[1, "contact_depth"]
    assert frame.new_depth_mm == pytest.approx(20.0, abs=1e-3)
    assert frame.contact_area_mm2 == rows.loc[1, "contact_area"]
    np.testing.assert_allclose(frame.new_field_mm, 20.0, atol=1e-3)

    # New rays run straight down the normal, to the box's bottom.
    np.testing.assert_allclose(frame.new_ends[:, :2], frame.points[:, :2], atol=1e-9)
    np.testing.assert_allclose(frame.new_ends[:, 2], BOX_BOTTOM_Z, atol=1e-3)

    # Old lines measure the stored field, and the emphasised vertex sets the frame's value.
    step = frame.old_ends - frame.points
    np.testing.assert_allclose(np.sqrt((step * step).sum(axis=1)), frame.old_field_mm, atol=2e-3)
    assert frame.old_field_mm[frame.old_emphasis] == pytest.approx(frame.old_depth_mm)
    assert frame.new_field_mm[frame.new_emphasis] == pytest.approx(frame.new_depth_mm)

    # The ids point at the same vertices the sidecar stored.
    np.testing.assert_allclose(np.asarray(block.forearm_mesh(0).vertices)[frame.vertex_ids], frame.points)
    np.testing.assert_allclose(frame.mean_normal, UP, atol=1e-9)


def test_frame_without_contact_has_no_lines(tables):
    rows, field = tables
    frame = make_block(rows, field, [far_hand(), box_hand(), box_hand()]).frame(0)
    assert not frame.contact and frame.old_depth_mm == 0.0
    assert len(frame.points) == 0 and frame.old_emphasis is None and frame.new_emphasis is None
    assert len(frame.hand_vertices) > 0


def test_frame_out_of_block_raises(tables):
    rows, field = tables
    block = make_block(rows, field, [far_hand(), box_hand(), box_hand()])
    with pytest.raises(IndexError):
        block.frame(3)


def test_frame_raises_when_the_hand_is_not_the_one_measured(tables):
    rows, field = tables
    other = box_hand(bottom_z=-530.0)
    block = make_block(rows, field, [far_hand(), other, other])
    with pytest.raises(StoredDepthMismatch, match="not the one"):
        block.frame(1)


def test_frame_raises_when_the_scan_is_not_the_one_measured(tables):
    rows, field = tables
    moved = plate(z=SKIN_Z - 1.0)
    block = make_block(rows, field, [far_hand(), box_hand(), box_hand()], skin=moved)
    with pytest.raises(StoredDepthMismatch, match="not measured on this forearm scan"):
        block.frame(1)


def test_frame_raises_on_a_tampered_new_vertex(tables):
    rows, field = tables
    # Leave the maximum and counts alone, so only the per-vertex check can see it.
    index = field.index[field["frame_index"] == 1][0]
    field.loc[index, "depth_along_normal_mm"] -= 1.0
    block = make_block(rows, field, [far_hand(), box_hand(), box_hand()])
    with pytest.raises(StoredDepthMismatch, match="recomputed ray"):
        block.frame(1)


def test_frame_raises_when_no_value_lines_differ(tables):
    rows, field = tables
    index = field.index[field["frame_index"] == 1][0]
    field.loc[index, "depth_along_normal_mm"] = np.nan
    rows.loc[1, "contact_depth_along_normal_no_value_count"] = 1
    block = make_block(rows, field, [far_hand(), box_hand(), box_hand()])
    with pytest.raises(StoredDepthMismatch, match="no-value"):
        block.frame(1)


def test_scan_in_effect_follows_the_stage_rule(tables):
    rows, field = tables
    block = ComparisonBlock(
        rows, field, {0: plate(), 2: plate()}, lambda i: box_hand(), instructions=instruction_table([0] * 3), label="x"
    )
    assert [block.forearm_key_at(i) for i in range(3)] == [0, 0, 2]


def test_block_traces_and_first_contact(tables):
    rows, field = tables
    block = make_block(rows, field, [far_hand(), box_hand(), box_hand()])
    assert len(block) == 3
    assert first_contact_frame(block) == 1
    np.testing.assert_array_equal(block.old_trace_mm, rows["contact_depth"])
    np.testing.assert_array_equal(block.new_trace_mm, rows["contact_depth_along_normal"])
    assert len(block.flagged_frames) == 0


def test_first_contact_raises_with_no_contact_in_the_block():
    rows, field = stored_tables([far_hand(), box_hand()], plate())
    block = ComparisonBlock(
        rows, field, {0: plate()}, lambda i: box_hand(), instructions=instruction_table([0, 0]), label="x"
    )
    block._rows = block._rows.assign(contact_detected=0)
    with pytest.raises(ValueError, match="no contact frame"):
        first_contact_frame(block)


# --- Printed text ------------------------------------------------------------


def test_readout_prints_values_and_reasons_in_clear_text():
    rows, field = stored_tables(
        [far_hand(), box_hand()], plate(), reasons={1: f"{REASON_POSE_JUMP};{REASON_DEPTH_PAST_LIMIT}"}
    )
    rows["implausible_geometry_reasons"] = rows["implausible_geometry_reasons"].astype(object)
    block = make_block(rows, field, [far_hand(), box_hand()])
    frame = block.frame(1)
    assert frame.implausible and frame.reasons == (REASON_POSE_JUMP, REASON_DEPTH_PAST_LIMIT)
    text = "\n".join(frame_readout_lines(frame))
    assert f"{frame.old_depth_mm:.2f} mm" in text
    assert "20.00 mm" in text
    assert "Contact area" in text
    assert "Lines with no value: 0" in text
    assert "implausible_geometry: YES" in text
    assert "pose jump" in text and "depth past the limit" in text
    assert "pose_jump" not in text


def test_readout_of_a_plain_frame():
    rows, field = stored_tables([far_hand(), box_hand()], plate())
    frame = make_block(rows, field, [far_hand(), box_hand()]).frame(0)
    text = "\n".join(frame_readout_lines(frame))
    assert "no contact" in text and "implausible_geometry: no" in text


# --- The instruction ---------------------------------------------------------


def test_instruction_at_returns_stored_values_in_a_trial_and_none_outside():
    table = instruction_table([0, 7, 0])
    assert instruction_at(table, 0) is None
    assert instruction_at(table, 1) == {"trial_id": "7", **STROKE}
    assert instruction_at(table, 2) is None


def test_instruction_at_refuses_a_frame_outside_the_table():
    with pytest.raises(IndexError):
        instruction_at(instruction_table([0]), 1)


def test_instruction_lines_print_as_stored_or_say_no_trial():
    assert instruction_lines(None) == ["Instruction: no trial"]
    text = " ".join(instruction_lines({"trial_id": "7", **STROKE}))
    for piece in ("trial_id 7", "speed_metadata = 24.0", "one finger tip", "force_metadata = light"):
        assert piece in text


def test_instruction_table_check_passes_and_refuses_a_wrong_length():
    check_instruction_table(instruction_table([0, 7]), 2, label="x")
    with pytest.raises(StoredDepthMismatch, match="rows for 3 frames"):
        check_instruction_table(instruction_table([0, 7]), 3, label="x")


def test_instruction_table_check_refuses_a_missing_column():
    with pytest.raises(StoredDepthMismatch, match="force_metadata"):
        check_instruction_table(instruction_table([0]).drop(columns="force_metadata"), 1, label="x")


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("force_metadata", np.nan),  # Partial, inside a trial.
        ("trial_on", "0"),  # An instruction outside a trial.
    ],
)
def test_instruction_table_check_refuses_inconsistent_rows(column, value):
    table = instruction_table([0, 7])
    table.loc[1, column] = value
    with pytest.raises(StoredDepthMismatch, match="first: \\[1\\]"):
        check_instruction_table(table, 2, label="x")


def test_instruction_table_check_refuses_a_blank_trial_that_would_read_as_no_trial():
    table = instruction_table([0, 7])
    table.loc[1, list(INSTRUCTION_COLUMNS)] = np.nan
    with pytest.raises(StoredDepthMismatch, match="first: \\[1\\]"):
        check_instruction_table(table, 2, label="x")


def test_frame_carries_and_prints_its_instruction():
    rows, field = stored_tables([far_hand(), box_hand()], plate())
    hands = [far_hand(), box_hand()]
    block = ComparisonBlock(
        rows, field, {0: plate()}, lambda i: hands[i], instructions=instruction_table([0, 7]), label="x"
    )
    assert block.frame(0).instruction is None
    assert "Instruction: no trial" in frame_readout_lines(block.frame(0))
    assert block.frame(1).instruction["force_metadata"] == "light"
    assert any("force_metadata = light" in line for line in frame_readout_lines(block.frame(1)))


def test_list_blocks_skips_folders_without_later_stages(tmp_path, monkeypatch):
    """A block folder holding only earlier stages is not a viewable block, and must not crash the listing."""
    import importlib
    import sys
    from unittest.mock import MagicMock

    # The module's heavy imports are stubbed in this environment (see conftest.py); list_blocks needs none of them.
    for name in ['preprocessing.forearm_extraction', 'preprocessing.motion_analysis.hand_tracking.data_access.hand_metadata_filehandler', 'preprocessing.motion_analysis.hand_tracking.models.hand_motion_manager']:
        monkeypatch.setitem(sys.modules, name, MagicMock())
    module = "preprocessing.motion_analysis.tactile_quantification.io.contact_depth_comparison_source"
    monkeypatch.delitem(sys.modules, module, raising=False)
    source = importlib.import_module(module)
    monkeypatch.delitem(sys.modules, module)

    (tmp_path / "block-order-01" / "kinematics_analysis").mkdir(parents=True)
    (tmp_path / "block-order-01" / "kinematics_analysis" / f"x{source._FIELD_SUFFIX}").write_text("")
    (tmp_path / "block-order-03" / "handstickers").mkdir(parents=True)
    (tmp_path / "block-order-04" / "kinematics_analysis").mkdir(parents=True)

    assert source.list_blocks(tmp_path) == [1]
