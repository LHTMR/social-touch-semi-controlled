"""Unit tests for postprocessing.contact_interpolation (synthetic fixtures only).

Phase 2 of docs/development/plans/active/contact-interpolation-import.md:
geodesic morph on a flat strip, anchor pass-through and flags, the four gap
reasons, and the fail-fast raises.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from postprocessing.contact_interpolation import (
    GapReasonCounts,
    anchor_rows_from_frame_index,
    build_surface_model,
    check_reference_vertex_count,
    interpolate_contact_column,
    load_forearm_vertices,
    parse_contact_point_cells,
    parse_contact_points,
)
from postprocessing.contact_interpolation.surface_morph import (
    reconstruct_path,
    walk_fractions,
)

ROWS_PER_GAP = 33  # 1 kHz rows between two 30 Hz kinect frames
PARAMS = dict(
    column="contact_points",
    precision=None,
    contact_mode="single",
    cluster_eps=4.0,
    min_cluster_size=3,
    max_surface_distance_mm=15.0,
    source="synthetic-block",
)


def _strip(length: int = 20, width: int = 4, spacing: float = 1.0, x0: float = 0.0) -> np.ndarray:
    """A flat regular grid in the z = 0 plane, (length+1) x (width+1) vertices."""
    xs, ys = np.meshgrid(np.arange(length + 1) * spacing + x0, np.arange(width + 1) * spacing)
    return np.column_stack([xs.ravel(), ys.ravel(), np.zeros(xs.size)])


def _cell(*points) -> str:
    return "[" + " ".join(f"[{x} {y} {z}]" for x, y, z in points) + "]"


def _block(cells, frames, lead: int = 0, tail: int = 0) -> pd.DataFrame:
    """A block with one anchor per entry of ``cells``, ROWS_PER_GAP rows apart.

    Non-anchor rows carry NaN in both columns, as in the merged CSVs.
    """
    n_rows = lead + (len(cells) - 1) * (ROWS_PER_GAP + 1) + 1 + tail
    contact = np.full(n_rows, np.nan, dtype=object)
    frame_index = np.full(n_rows, np.nan)
    for k, (cell, frame) in enumerate(zip(cells, frames)):
        row = lead + k * (ROWS_PER_GAP + 1)
        contact[row] = cell
        frame_index[row] = frame
    return pd.DataFrame({"frame_index": frame_index, "contact_points": contact})


def _run(frame: pd.DataFrame, vertices: np.ndarray, **overrides):
    rows, frames = anchor_rows_from_frame_index(frame["frame_index"], "synthetic-block")
    params = {**PARAMS, **overrides}
    return interpolate_contact_column(frame, rows, frames, build_surface_model(vertices, k=8),
                                      **params)


# ------------------------------------------------------------ flat strip

def test_flat_strip_morph_follows_the_geodesic():
    vertices = _strip()
    a, b = (0.0, 2.0, 0.0), (20.0, 2.0, 0.0)
    frame = _block([_cell(a), _cell(b)], [10, 11])

    result, counts = _run(frame, vertices)

    inner = result["contact_points_interpolated"].iloc[1:1 + ROWS_PER_GAP]
    points = [parse_contact_points(cell) for cell in inner]
    assert all(len(p) == 1 for p in points)
    xyz = np.array([p[0] for p in points])
    np.testing.assert_array_equal(xyz[:, 1], 2.0)  # stays on the straight geodesic
    np.testing.assert_array_equal(xyz[:, 2], 0.0)  # never leaves the surface
    assert (np.diff(xyz[:, 0]) >= 0).all()  # moves monotonically A -> B
    # Inner rows stay between the anchors and actually travel. Positions are
    # vertices, so the last inner row may already sit on B (walk rounds up).
    assert a[0] < xyz[0, 0] < xyz[-1, 0] <= b[0]
    assert counts == GapReasonCounts(interpolated=1, onset=0, offset=0, frame_skip=0,
                                     no_contact=0, rows_interpolated=ROWS_PER_GAP)


def test_walk_lands_exactly_on_both_endpoints():
    vertices = _strip()
    model = build_surface_model(vertices, k=8)
    source, target = 2 * 21 + 0, 2 * 21 + 20  # (0, 2, 0) and (20, 2, 0)
    path = reconstruct_path(model.geo_pred[source], source, target)
    assert walk_fractions(path, vertices, [0.0, 1.0]) == [source, target]


# ------------------------------------------------------- anchors and flags

def test_anchor_rows_verbatim_and_interpolated_flag():
    vertices = _strip()
    # Deliberately unusual but valid formatting: the output must keep it as is.
    first = "[[0.0   2.0 0.0]\n [1.0 2.0 0.0]]"
    second = "[[ 20.00 2.0 0.0 ] [19.0 2.0 0.0]]"
    frame = _block([first, second], [0, 1], lead=5, tail=7)

    result, _ = _run(frame, vertices)

    out = result["contact_points_interpolated"]
    flags = result["contact_points_is_interpolated"]
    anchors = frame.index[frame["frame_index"].notna()]
    for row in anchors:
        assert out[row] is frame["contact_points"][row]  # the very same string
    assert out[anchors[0]] == first and out[anchors[1]] == second
    assert flags.dtype == bool
    assert not flags[anchors].any()
    assert flags[anchors[0] + 1:anchors[1] - 1].all()
    assert flags.sum() == ROWS_PER_GAP
    # No extrapolation before the first or after the last anchor.
    assert out[:anchors[0]].isna().all() and out[anchors[1] + 1:].isna().all()
    assert result.index.equals(frame.index)


def test_the_four_gap_reasons_are_left_empty_and_counted():
    vertices = _strip()
    p = _cell((5.0, 2.0, 0.0))
    q = _cell((6.0, 2.0, 0.0))
    #       onset  interp interp  frame_skip  offset  no_contact
    cells = ["[]", p, q, p, q, "[]", "[]"]
    frames = [0, 1, 2, 3, 5, 6, 7]
    frame = _block(cells, frames)

    result, counts = _run(frame, vertices)

    assert counts.as_dict() == {"interpolated": 2, "onset": 1, "offset": 1, "frame_skip": 1,
                                "no_contact": 1, "rows_interpolated": 2 * ROWS_PER_GAP}
    flags = result["contact_points_is_interpolated"].to_numpy()
    gap = lambda k: slice(k * (ROWS_PER_GAP + 1) + 1, (k + 1) * (ROWS_PER_GAP + 1))
    for k in (0, 3, 4, 5):  # onset, frame_skip, offset, no_contact
        assert not flags[gap(k)].any()
        assert result["contact_points_interpolated"].iloc[gap(k)].isna().all()
    for k in (1, 2):
        assert flags[gap(k)].all()


def test_single_anchor_touch_is_left_unfilled():
    frame = _block([_cell((5.0, 2.0, 0.0))], [3], lead=4, tail=4)
    result, counts = _run(frame, _strip())
    assert not result["contact_points_is_interpolated"].any()
    assert counts.interpolated == 0 and counts.rows_interpolated == 0


# --------------------------------------------------------------- fail fast

@pytest.mark.parametrize("cell", [
    "[[1.0 2.0]]",  # two fields
    "[[1.0 2.0 3.0 4.0]]",  # four fields
    "[[1.0 2.0 x]]",  # not a number
    "[[1.0 2.0 3.0]] trailing",  # text outside the cell
    "",  # empty string is not a cell
])
def test_malformed_cell_raises(cell):
    with pytest.raises(ValueError):
        parse_contact_points(cell)


@pytest.mark.parametrize("cell", [np.nan, None, 3.0])
def test_non_string_cell_raises(cell):
    with pytest.raises(ValueError):
        parse_contact_points(cell)


def test_non_string_anchor_cell_raises_with_row_and_frame():
    frame = _block([_cell((0.0, 2.0, 0.0)), _cell((1.0, 2.0, 0.0))], [4, 5])
    frame.loc[ROWS_PER_GAP + 1, "contact_points"] = np.nan
    with pytest.raises(ValueError, match=r"row 34 \(frame 5\)"):
        _run(frame, _strip())


def test_malformed_anchor_cell_raises_with_row_and_frame():
    frame = _block([_cell((0.0, 2.0, 0.0)), "[[1.0 2.0]]"], [4, 5])
    with pytest.raises(ValueError, match=r"row 34 \(frame 5\)"):
        _run(frame, _strip())


def test_contact_on_non_anchor_row_raises():
    frame = _block([_cell((0.0, 2.0, 0.0)), _cell((1.0, 2.0, 0.0))], [0, 1])
    frame.loc[3, "contact_points"] = _cell((0.0, 2.0, 0.0))
    with pytest.raises(ValueError, match="row 3 is not a kinect-frame row"):
        _run(frame, _strip())


def test_unreachable_geodesic_raises():
    # Two strips 100 mm apart: two components of the surface graph.
    vertices = np.vstack([_strip(length=5), _strip(length=5, x0=100.0)])
    frame = _block([_cell((0.0, 2.0, 0.0)), _cell((105.0, 2.0, 0.0))], [0, 1])
    with pytest.raises(RuntimeError, match="frames 0 -> 1"):
        _run(frame, vertices)


def test_endpoint_off_the_surface_raises():
    frame = _block([_cell((0.0, 2.0, 0.0)), _cell((10.0, 2.0, 20.0))], [0, 1])
    with pytest.raises(ValueError, match="more than 15.0 mm"):
        _run(frame, _strip())


def test_interpolated_point_off_the_surface_raises():
    # Vertices 0.3 mm apart; rounding the written points to whole mm moves
    # them up to 0.5 mm off the surface, beyond a 0.1 mm limit. The anchors sit
    # exactly on vertices, so only the post-condition can catch it.
    vertices = _strip(length=20, width=2, spacing=0.3)
    a, b = tuple(vertices[21]), tuple(vertices[41])
    frame = _block([_cell(a), _cell(b)], [0, 1])
    with pytest.raises(ValueError, match="interpolated contacts"):
        _run(frame, vertices, precision=0, max_surface_distance_mm=0.1)


def test_non_increasing_frame_index_raises():
    frame = _block([_cell((0.0, 2.0, 0.0)), _cell((1.0, 2.0, 0.0))], [7, 7])
    with pytest.raises(ValueError, match="not strictly increasing"):
        _run(frame, _strip())


def test_unknown_contact_mode_raises():
    frame = _block([_cell((0.0, 2.0, 0.0)), _cell((1.0, 2.0, 0.0))], [0, 1])
    with pytest.raises(ValueError, match="contact_mode"):
        _run(frame, _strip(), contact_mode="guess")


def test_anchor_rows_from_frame_index():
    rows, frames = anchor_rows_from_frame_index([np.nan, 4.0, np.nan, 5.0], "b")
    np.testing.assert_array_equal(rows, [1, 3])
    np.testing.assert_array_equal(frames, [4, 5])
    with pytest.raises(ValueError, match="no kinect frame index"):
        anchor_rows_from_frame_index([np.nan, np.nan], "b")
    with pytest.raises(ValueError, match="not an integer"):
        anchor_rows_from_frame_index([np.nan, 4.5], "b")


def test_vertex_count_mismatch_and_missing_key_raise():
    check_reference_vertex_count(105, {"reference_ply_vertex_count": "105"}, "block")
    with pytest.raises(ValueError, match="105 vertices"):
        check_reference_vertex_count(104, {"reference_ply_vertex_count": "105"}, "block")
    with pytest.raises(ValueError, match="no 'reference_ply_vertex_count'"):
        check_reference_vertex_count(105, {"units": "mm"}, "block")
    with pytest.raises(ValueError, match="not an integer"):
        check_reference_vertex_count(105, {"reference_ply_vertex_count": "many"}, "block")


@pytest.mark.parametrize("text", [True, False])
def test_load_forearm_vertices_reads_ply_in_file_order(tmp_path, text):
    plyfile = pytest.importorskip("plyfile")
    vertices = _strip(length=3, width=1) + np.array([0.5, -1.0, 2.0])
    data = np.array([tuple(v) for v in vertices], dtype=[("x", "f8"), ("y", "f8"), ("z", "f8")])
    path = tmp_path / "forearm.ply"
    plyfile.PlyData([plyfile.PlyElement.describe(data, "vertex")], text=text).write(str(path))
    np.testing.assert_array_equal(load_forearm_vertices(path), vertices)


# ------------------------------------------------------------------ parser

def test_bulk_parse_matches_per_cell_parse():
    cells = ["[]", "[[1.0 2.0 3.0]]", "[[-1.5 0.25 1e1]\n [4, 5, 6]]", "[ ]"]
    coords, offsets = parse_contact_point_cells(cells)
    for k, cell in enumerate(cells):
        expected = np.array(parse_contact_points(cell), dtype=np.float64).reshape(-1, 3)
        np.testing.assert_array_equal(coords[offsets[k]:offsets[k + 1]], expected)
    assert parse_contact_points(cells[2]) == [(-1.5, 0.25, 10.0), (4.0, 5.0, 6.0)]


def test_bulk_parse_names_the_bad_cell():
    with pytest.raises(ValueError, match="row 9"):
        parse_contact_point_cells(["[]", "[[1 2]]"], labels=["row 3", "row 9"])
