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
    MeasuredDepths,
    anchor_rows_from_frame_index,
    build_surface_model,
    check_reference_vertex_count,
    interpolate_contact_column,
    load_forearm_colours,
    load_forearm_vertices,
    parse_contact_point_cells,
    parse_contact_points,
    parse_depth_cells,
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
    touch_scope="any",  # the pre-Decision 54 rule; within_touch has its own tests
    source="synthetic-block",
)


def _strip(length: int = 20, width: int = 4, spacing: float = 1.0, x0: float = 0.0) -> np.ndarray:
    """A flat regular grid in the z = 0 plane, (length+1) x (width+1) vertices."""
    xs, ys = np.meshgrid(np.arange(length + 1) * spacing + x0, np.arange(width + 1) * spacing)
    return np.column_stack([xs.ravel(), ys.ravel(), np.zeros(xs.size)])


def _old_camera():
    """The elevation/azimuth camera the review renderer used before Decision K."""
    from postprocessing.contact_interpolation.review_camera import camera_from_elev_azim

    return camera_from_elev_azim(22.0, -58.0)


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


def _model(vertices: np.ndarray, cache: int = 64):
    return build_surface_model(vertices, k=8, max_cached_sources=cache)


def _synthetic_depth(frame_index: int, j: int) -> float:
    """A signed depth that differs per frame and per point."""
    return -(1.0 + 0.5 * (frame_index % 4) + 0.125 * j)


def _measured_depths(frame: pd.DataFrame, vertices: np.ndarray) -> MeasuredDepths:
    """One depth row per anchor contact point, in cell order (the parquet layout).

    Unparsable cells are skipped: the function under test raises on them.
    """
    from scipy.spatial import cKDTree

    tree = cKDTree(vertices)
    f, v, d = [], [], []
    for row in np.flatnonzero(frame["frame_index"].notna().to_numpy()):
        try:
            points = np.asarray(parse_contact_points(frame["contact_points"].iloc[row]),
                                dtype=np.float64).reshape(-1, 3)
        except ValueError:
            continue
        if not len(points):
            continue
        _, ids = tree.query(points)
        fi = int(frame["frame_index"].iloc[row])
        f += [fi] * len(points)
        v += ids.tolist()
        d += [_synthetic_depth(fi, j) for j in range(len(points))]
    return MeasuredDepths(np.asarray(f, np.int64), np.asarray(v, np.int64),
                          np.asarray(d, np.float64))


def _run(frame: pd.DataFrame, vertices: np.ndarray, **overrides):
    rows, frames = anchor_rows_from_frame_index(frame["frame_index"], "synthetic-block")
    params = {**PARAMS, "measured_depths": _measured_depths(frame, vertices),
              "depth_output_column": "contact_depths_interpolated",
              "times": np.arange(len(frame), dtype=np.float64) / 1000.0,
              "touch_ids": np.ones(len(frame), dtype=np.float64), **overrides}
    return interpolate_contact_column(frame, rows, frames, _model(vertices),
                                      **params)


def _depths_of(result: pd.DataFrame, row: int) -> np.ndarray:
    values, _ = parse_depth_cells([result["contact_depths_interpolated"].iloc[row]], [f"row {row}"])
    return values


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
                                     no_contact=0, touch_boundary=0, rows_interpolated=ROWS_PER_GAP,
                                     empty_share_single_vertex=0, no_nerve_time_rows=0,
                                     no_nerve_time_anchors=0)


def test_walk_lands_exactly_on_both_endpoints():
    vertices = _strip()
    model = _model(vertices)
    source, target = 2 * 21 + 0, 2 * 21 + 20  # (0, 2, 0) and (20, 2, 0)
    path = reconstruct_path(model.geodesics.predecessors(source), source, target)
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
                                "no_contact": 1, "touch_boundary": 0, "rows_interpolated": 2 * ROWS_PER_GAP,
                                "empty_share_single_vertex": 0, "no_nerve_time_rows": 0,
                                "no_nerve_time_anchors": 0}
    flags = result["contact_points_is_interpolated"].to_numpy()
    gap = lambda k: slice(k * (ROWS_PER_GAP + 1) + 1, (k + 1) * (ROWS_PER_GAP + 1))
    for k in (0, 3, 4, 5):  # onset, frame_skip, offset, no_contact
        assert not flags[gap(k)].any()
        assert result["contact_points_interpolated"].iloc[gap(k)].isna().all()
    for k in (1, 2):
        assert flags[gap(k)].all()


def test_within_touch_leaves_touch_boundary_gaps_empty():
    """Decision 54: the touch labels are an array from the caller, read on anchors only."""
    vertices = _strip()
    cells = [_cell((float(x), 2.0, 0.0)) for x in range(2, 18, 2)]  # 8 contacting anchors
    frame = _block(cells, list(range(10, 18)), lead=3, tail=3)
    anchors = np.flatnonzero(frame["frame_index"].notna().to_numpy())
    labels = np.full(len(frame), np.nan)  # NaN on the 1 kHz rows, as in the merged CSVs
    #                  fill boundary fill boundary boundary boundary fill
    labels[anchors] = [1, 1, 2, 2, 0, 0, 3, 3]

    within, c_within = _run(frame, vertices, touch_ids=labels, touch_scope="within_touch")
    anyone, c_any = _run(frame, vertices, touch_ids=labels, touch_scope="any")

    assert (c_within.interpolated, c_within.touch_boundary) == (3, 4)
    assert (c_any.interpolated, c_any.touch_boundary) == (7, 0)
    gap = lambda k: slice(anchors[k] + 1, anchors[k + 1])
    flags = within["contact_points_is_interpolated"].to_numpy()
    for k in range(7):
        filled = k in (0, 2, 6)
        assert (flags[gap(k)] == filled).all()
    pd.testing.assert_frame_equal(within[flags], anyone[flags])  # filled as under 'any'
    assert within.loc[~flags & frame["frame_index"].isna().to_numpy(),
                      "contact_points_interpolated"].isna().all()


@pytest.mark.parametrize("bad", [np.nan, 0.5, -1.0])
def test_missing_or_invalid_touch_label_on_an_anchor_raises(bad):
    frame = _block([_cell((0.0, 2.0, 0.0)), _cell((1.0, 2.0, 0.0))], [4, 5])
    labels = np.full(len(frame), np.nan)
    labels[[0, ROWS_PER_GAP + 1]] = [1.0, bad]
    for scope in ("within_touch", "any"):
        with pytest.raises(ValueError, match=r"row 34 \(a Kinect-frame row\): touch label"):
            _run(frame, _strip(), touch_ids=labels, touch_scope=scope)
    with pytest.raises(ValueError, match="touch_scope"):
        _run(frame, _strip(), touch_ids=np.ones(len(frame)), touch_scope="touch")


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


# ------------------------------------------------- on-demand geodesics (C)

def test_geodesic_cache_matches_all_pairs():
    from scipy.sparse.csgraph import dijkstra

    from postprocessing.contact_interpolation import GeodesicCache
    from postprocessing.contact_interpolation.surface_morph import build_surface_graph

    rng = np.random.default_rng(3)
    vertices = _strip(length=12, width=5) + rng.normal(0.0, 0.05, (13 * 6, 3))
    graph = build_surface_graph(vertices, k=6)
    all_dist, all_pred = dijkstra(graph, directed=False, return_predecessors=True)

    cache = GeodesicCache(graph, max_cached_sources=5)  # far below N: forces eviction
    for _ in range(40):
        sources = rng.choice(len(vertices), size=rng.integers(1, 9))
        targets = rng.choice(len(vertices), size=rng.integers(1, 9))
        np.testing.assert_array_equal(cache.distances(sources, targets),
                                      all_dist[np.ix_(sources, targets)])
        s = int(sources[0])
        np.testing.assert_array_equal(cache.predecessors(s), all_pred[s])
        t = int(targets[0])
        assert cache.path(s, t) == reconstruct_path(all_pred[s], s, t)
    assert cache.misses > 0 and cache.hits > 0


def test_geodesic_cache_rejects_empty_capacity():
    from postprocessing.contact_interpolation import GeodesicCache
    from postprocessing.contact_interpolation.surface_morph import build_surface_graph

    with pytest.raises(ValueError, match="max_cached_sources"):
        GeodesicCache(build_surface_graph(_strip(), k=4), 0)


# ------------------------------------------------ empty cluster share (A)

def test_empty_share_assigns_single_nearest_vertex_and_is_counted():
    from postprocessing.contact_interpolation.surface_morph import nearest_share, pair_clusters

    vertices = _strip(length=20, width=0)  # a line of 21 vertices, 1 mm apart
    model = _model(vertices)
    # Claimant 0 sits at x = 0..1; claimant 1 at x = 9..10. The shared patch
    # (x = 11..13) is entirely closer to claimant 1, so claimant 0's share is empty.
    claimants = [np.array([0, 1]), np.array([9, 10])]
    members = np.array([11, 12, 13])
    part, single = nearest_share(members, claimants, 0, model.geodesics)
    assert single is True
    np.testing.assert_array_equal(part, [11])  # the geodesically nearest member
    part, single = nearest_share(members, claimants, 1, model.geodesics)
    assert single is False
    np.testing.assert_array_equal(part, members)

    # Two fingers merging into one patch far on one side: counted once.
    paired, n_single = pair_clusters(claimants, [members], model.geodesics)
    assert n_single == 1 and len(paired) == 2


def test_empty_share_gap_is_interpolated_and_counted_per_gap():
    vertices = _strip(length=40, width=0)
    two_fingers = _cell((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0),
                        (20.0, 0.0, 0.0), (21.0, 0.0, 0.0), (22.0, 0.0, 0.0))
    one_patch_far_right = _cell((30.0, 0.0, 0.0), (31.0, 0.0, 0.0), (32.0, 0.0, 0.0))
    frame = _block([two_fingers, one_patch_far_right, two_fingers], [0, 1, 2])

    result, counts = _run(frame, vertices, contact_mode="multi")

    assert counts.interpolated == 2
    # Merge (gap 1) and split (gap 2) both leave the left finger an empty share.
    assert counts.empty_share_single_vertex == 2
    assert result["contact_points_is_interpolated"].sum() == 2 * ROWS_PER_GAP


# -------------------------------------------------- touches and chapters

def _labelled_block(touch_specs, n_rows_per_anchor: int = 3) -> tuple:
    """A block of labelled touches; returns (frame, anchor_rows).

    ``touch_specs`` holds one (touch_id, gesture, size, speed, force, trial,
    n_anchors) per touch.
    """
    records = []
    n_anchors_so_far = 0
    for tid, gesture, size, speed, force, trial, n_anchors in touch_specs:
        for _ in range(n_anchors):
            records.append(dict(frame_index=float(n_anchors_so_far), single_touch_id=tid,
                                type_metadata=gesture, contact_area_metadata=size,
                                speed_metadata=speed, force_metadata=force, trial_id=trial))
            n_anchors_so_far += 1
            records += [dict()] * (n_rows_per_anchor - 1)  # 1 kHz rows: all NaN
    frame = pd.DataFrame.from_records(records,
                                      columns=["frame_index", "single_touch_id", "type_metadata",
                                               "contact_area_metadata", "speed_metadata",
                                               "force_metadata", "trial_id"])
    return frame, np.flatnonzero(frame["frame_index"].notna().to_numpy())


def _touches(specs, block="block-order-01"):
    from postprocessing.contact_interpolation.review_touches import touches_from_block

    frame, rows = _labelled_block(specs)
    return touches_from_block(frame, rows, session="S", block=block)


def test_touches_from_block_labels():
    touches = _touches([
        (0.0, "tap", "whole hand", 9.0, "light", 1, 2),  # id 0: between touches
        (5.0, "tap", "whole hand", 9.0, "strong", 7, 3),
        (6.0, "tap", "whole hand", 24.0, "light", 8, 1),
    ])
    assert [t.single_touch_id for t in touches] == [5, 6]
    first = touches[0]
    assert (first.gesture, first.contact_size, first.speed_cm_s, first.force,
            first.trial_id) == ("tap", "whole hand", 9.0, "strong", 7)
    assert len(first.anchor_rows) == 3
    assert "touch 5" in first.label and "9 cm/s" in first.label and "strong" in first.label


def test_touch_with_two_speed_values_raises():
    from postprocessing.contact_interpolation.review_touches import touches_from_block

    frame, rows = _labelled_block([(3.0, "tap", "whole hand", 9.0, "light", 1, 2)])
    frame.loc[rows[1], "speed_metadata"] = 24.0
    with pytest.raises(ValueError, match="'speed_metadata' takes 2 values"):
        touches_from_block(frame, rows, session="S", block="block-order-01")


def test_touch_with_missing_label_raises():
    from postprocessing.contact_interpolation.review_touches import touches_from_block

    frame, rows = _labelled_block([(3.0, "tap", "whole hand", 9.0, "light", 1, 2)])
    frame.loc[rows[0], "force_metadata"] = np.nan
    with pytest.raises(ValueError, match="have no 'force_metadata'"):
        touches_from_block(frame, rows, session="S", block="block-order-01")


def test_block_id_from_filename():
    from postprocessing.contact_interpolation.review_touches import block_id_from_filename

    assert block_id_from_filename(
        "2022-06-14_ST13-01_semicontrolled_block-order-04_merged_data_pca-xyz.csv"
    ) == "block-order-04"
    with pytest.raises(ValueError, match="block-order-NN"):
        block_id_from_filename("2022-06-14_ST13-01_semicontrolled_block-order04_kinect.mp4")


FILENAME_LABEL_OPTIONS = {
    "gesture": {"tap": "tap", "stroke": "stroke"},
    "contact_size": {"one finger tip": "1-finger", "whole hand": "whole-hand"},
}


def _filename_labels():
    from postprocessing.contact_interpolation.review_touches import FilenameLabels

    return FilenameLabels.from_options(FILENAME_LABEL_OPTIONS, "filename_labels")


def test_review_file_names_carry_gesture_and_contact_size():
    from postprocessing.contact_interpolation.review_touches import (
        block_touch_label, chapters_name, review_video_name,
    )

    labels = _filename_labels()
    tap_finger = _touches([(1.0, "tap", "one finger tip", 9.0, "light", 1, 2),
                           (2.0, "tap", "one finger tip", 24.0, "strong", 2, 2)])
    label = block_touch_label(tap_finger, labels, "S block-order-01")
    assert label == "tap_1-finger"
    assert review_video_name("block-order-01", label) == "block-order-01_tap_1-finger_review.mp4"
    assert chapters_name("block-order-01", label) == "block-order-01_tap_1-finger_chapters.csv"
    stroke_hand = _touches([(1.0, "stroke", "whole hand", 3.0, "light", 1, 2)])
    assert block_touch_label(stroke_hand, labels, "S block-order-02") == "stroke_whole-hand"


def test_review_file_name_unmapped_value_raises():
    from postprocessing.contact_interpolation.review_touches import block_touch_label

    labels = _filename_labels()
    with pytest.raises(KeyError, match="gesture 'pinch' has no filename label"):
        block_touch_label(_touches([(1.0, "pinch", "whole hand", 9.0, "light", 1, 2)]),
                          labels, "S block-order-01")
    with pytest.raises(KeyError, match="contact size 'two fingers' has no filename label"):
        block_touch_label(_touches([(1.0, "tap", "two fingers", 9.0, "light", 1, 2)]),
                          labels, "S block-order-01")


def test_review_file_name_mixed_block_raises():
    from postprocessing.contact_interpolation.review_touches import (
        block_filename_label, block_touch_label,
    )

    labels = _filename_labels()
    mixed_gesture = _touches([(1.0, "tap", "whole hand", 9.0, "light", 1, 2),
                              (2.0, "stroke", "whole hand", 9.0, "light", 2, 2)])
    with pytest.raises(ValueError, match=r"2 gesture value\(s\) \['stroke', 'tap'\]"):
        block_touch_label(mixed_gesture, labels, "S block-order-01")
    mixed_size = _touches([(1.0, "tap", "whole hand", 9.0, "light", 1, 2),
                           (2.0, "tap", "one finger tip", 9.0, "light", 2, 2)])
    with pytest.raises(ValueError, match=r"2 contact size value\(s\)"):
        block_touch_label(mixed_size, labels, "S block-order-01")
    with pytest.raises(ValueError, match=r"0 gesture value\(s\)"):
        block_filename_label([], [], labels, "S block-order-01")


def test_filename_labels_option_is_validated():
    from postprocessing.contact_interpolation.review_touches import FilenameLabels

    with pytest.raises(KeyError, match="contact_size must be a non-empty mapping"):
        FilenameLabels.from_options({"gesture": {"tap": "tap"}}, "filename_labels")
    with pytest.raises(KeyError, match="unknown key"):
        FilenameLabels.from_options({**FILENAME_LABEL_OPTIONS, "speed": {"9": "9"}},
                                    "filename_labels")
    with pytest.raises(ValueError, match="is not a filename slug"):
        FilenameLabels.from_options({"gesture": {"tap": "tap"},
                                     "contact_size": {"whole hand": "whole hand"}},
                                    "filename_labels")


def test_shipped_review_yaml_filename_labels():
    from pathlib import Path

    from ruamel.yaml import YAML

    from postprocessing.contact_interpolation.review_touches import FilenameLabels

    path = (Path(__file__).resolve().parents[2] / "configs"
            / "contact_interpolation_review_dag.yaml")
    config = YAML(typ="rt").load(path.read_text(encoding="utf-8"))
    options = config["tasks"]["render_review_videos"]["options"]["filename_labels"]
    labels = FilenameLabels.from_options(options, "filename_labels")
    shipped = {
        "gesture": FILENAME_LABEL_OPTIONS["gesture"],
        "contact_size": {**FILENAME_LABEL_OPTIONS["contact_size"],
                         "two finger pads": "2-finger"},
    }
    assert labels == FilenameLabels(**shipped)


def test_anchor_labels_mark_the_rows_between_touches():
    from postprocessing.contact_interpolation.review_touches import anchor_labels

    specs = [(0.0, "tap", "one finger tip", 9.0, "light", 0, 2),
             (4.0, "tap", "one finger tip", 9.0, "light", 1, 2),
             (0.0, "tap", "one finger tip", 9.0, "light", 0, 1)]
    _, rows = _labelled_block(specs)
    labels = anchor_labels(rows, _touches(specs), "no touch")
    assert labels[0] == labels[1] == labels[4] == "no touch"
    assert labels[2] == labels[3] and "touch 4" in labels[2]


def test_format_video_time():
    from postprocessing.contact_interpolation.review_touches import format_video_time

    assert format_video_time(0) == "00:00.0"
    assert format_video_time(83.46) == "01:23.5"
    assert format_video_time(3725.0) == "62:05.0"
    with pytest.raises(ValueError):
        format_video_time(-1)


def test_chapters_table_places_each_touch_in_the_video():
    from postprocessing.contact_interpolation.review_touches import (
        chapters_table, touches_from_block,
    )
    from postprocessing.contact_interpolation.review_video import aligned_sample_rows

    specs = [(0.0, "tap", "whole hand", 9.0, "light", 0, 2),
             (7.0, "tap", "whole hand", 24.0, "strong", 3, 3),
             (0.0, "tap", "whole hand", 9.0, "light", 0, 1)]
    frame, rows = _labelled_block(specs, n_rows_per_anchor=30)
    sampled = aligned_sample_rows(rows, 3)  # 10 frames per 30-row interval
    touches = touches_from_block(frame, rows, session="S", block="block-order-01")
    table = chapters_table(touches, sampled, fps=10.0)
    assert table.to_dict("records") == [{
        "single_touch_id": 7, "trial": 3, "gesture": "tap", "contact_size": "whole hand",
        "speed_cm_s": 24.0, "force": "strong",
        "video_start": "00:02.0",  # anchor 2 = video frame 20 at 10 fps
        "video_end": "00:04.1",    # anchor 4 = video frame 40, shown until 4.1 s
        "n_anchors": 3,
    }]


# ------------------------------------------------------------ review index

def test_review_index_columns_and_reviewer_protection(tmp_path):
    from postprocessing.contact_interpolation.review_touches import (
        REVIEW_INDEX_COLUMNS, require_no_review_entries, review_index_row, write_review_index,
    )

    touches = _touches([(4.0, "tap", "whole hand", 9.0, "moderate", 2, 2),
                        (5.0, "tap", "whole hand", 24.0, "light", 3, 2)])
    path = write_review_index(
        [review_index_row("S", "block-order-01", touches, tmp_path / "v.mp4", 1234.56)],
        tmp_path / "review_index.csv")
    table = pd.read_csv(path, keep_default_na=False)
    assert tuple(table.columns) == REVIEW_INDEX_COLUMNS
    row = table.iloc[0]
    assert (row["session"], row["block"], row["gesture"], row["contact_size"],
            row["video_duration"], row["verdict"], row["notes"]) == (
        "S", "block-order-01", "tap", "whole hand", "20:34.6", "", "")

    require_no_review_entries(path)  # empty verdicts: may be overwritten
    table.loc[0, "verdict"] = "ok"
    table.to_csv(path, index=False)
    with pytest.raises(RuntimeError, match="Refusing to overwrite"):
        require_no_review_entries(path)


def test_patch_colours_follow_a_moving_patch():
    from postprocessing.contact_interpolation.review_video import PATCH_COLORS, PatchColours

    colours = PatchColours(eps=4.0, min_size=3, palette=PATCH_COLORS)

    def finger(x):
        return np.array([[x, 0.0, 0.0], [x + 1, 0.0, 0.0], [x + 2, 0.0, 0.0]])

    first = colours(np.vstack([finger(0.0), finger(30.0)]))
    # Next frame: both fingers moved 3 mm, listed in the other order. Each
    # keeps its colour, whatever label the clustering gives it.
    second = colours(np.vstack([finger(33.0), finger(3.0)]))
    assert first[0] != first[3]
    assert second[0] == first[3] and second[3] == first[0]
    colours.reset()
    assert colours(finger(100.0))[0] == first[0]  # after a reset: lowest colour again


# ------------------------------------------------------ review rendering

def test_aligned_sample_rows_puts_every_anchor_on_a_frame():
    from postprocessing.contact_interpolation.review_video import aligned_sample_rows

    anchors = np.array([10, 44, 78, 146])
    rows = aligned_sample_rows(anchors, 3)
    assert set(anchors.tolist()) <= set(rows.tolist())
    assert (np.diff(rows) > 0).all() and rows[0] == 10 and rows[-1] == 146
    assert len(rows) == 11 + 11 + 23 + 1
    with pytest.raises(ValueError, match=">= 2 anchor rows"):
        aligned_sample_rows(np.array([5]), 3)


def test_review_tasks_end_to_end_on_a_synthetic_session(tmp_path):
    """interpolate_block_contacts -> CSV + JSON; render_block_video -> mp4 + chapters."""
    cv2 = pytest.importorskip("cv2")
    plyfile = pytest.importorskip("plyfile")
    import json

    import pyarrow as pa
    import pyarrow.parquet as pq

    from postprocessing.contact_interpolation.review_tasks import (
        InterpolationParams, block_penetration_clim, interpolate_block_contacts,
        read_review_columns, render_block_video,
    )
    from postprocessing.contact_interpolation.review_touch_filter import VideoCut
    from postprocessing.contact_interpolation.review_touches import touches_from_block
    from postprocessing.contact_interpolation.review_video import RenderParams

    vertices = _strip()
    ply = tmp_path / "forearm_rf_centered" / "S_forearm.ply"
    ply.parent.mkdir()
    data = np.array([tuple(v) for v in vertices], dtype=[("x", "f8"), ("y", "f8"), ("z", "f8")])
    plyfile.PlyData([plyfile.PlyElement.describe(data, "vertex")]).write(str(ply))

    blocks = tmp_path / "blocks_rf_centered"
    blocks.mkdir()
    stem = "S_semicontrolled_block-order-01_merged_data_pca-xyz"
    parquet = blocks / "S_semicontrolled_block-order-01_contact_depth_field_pca-xyz.parquet"
    # One depth row per contact point of frames 7, 8 and 9 (the parquet layout).
    depth_rows = [(7, _vid(2, 2), -1.5), (8, _vid(6, 2), -3.25),
                  (9, _vid(10, 2), -0.5), (9, _vid(11, 2), -2.0)]
    ids = np.array([r[1] for r in depth_rows], np.int32)
    xyz = vertices[ids].astype(np.float32)
    table = pd.DataFrame({
        "frame_index": np.array([r[0] for r in depth_rows], np.int32),
        "time_s": np.array([r[0] / 30.0 for r in depth_rows]),
        "x": xyz[:, 0], "y": xyz[:, 1], "z": xyz[:, 2],
        "signed_depth_mm": np.array([r[2] for r in depth_rows]), "vertex_id": ids})
    _write_depth_parquet(parquet, table, DEPTH_META)

    # Anchors: no touch, touch 3 (three frames), no touch.
    cells = ["[]", _cell((2.0, 2.0, 0.0)), _cell((6.0, 2.0, 0.0)),
             _cell((10.0, 2.0, 0.0), (11.0, 2.0, 0.0)), "[]"]
    frame = _block(cells, [6, 7, 8, 9, 10], lead=2, tail=2)
    frame["time_nerve"] = np.arange(len(frame)) / 1000.0
    is_anchor = frame["frame_index"].notna().to_numpy()
    in_touch = np.isin(frame["frame_index"].to_numpy(), [7, 8, 9])
    frame["single_touch_id"] = np.where(in_touch, 3.0, np.where(is_anchor, 0.0, np.nan))
    for column, value in (("type_metadata", "stroke"), ("contact_area_metadata", "one finger tip"),
                          ("speed_metadata", 9.0), ("force_metadata", "light"),
                          ("trial_id", 1.0)):
        frame[column] = np.where(in_touch, value, None)
    csv = blocks / f"{stem}.csv"
    frame.to_csv(csv, index=False)

    out_dir = tmp_path / "contact_interpolation_review"
    params = InterpolationParams(k_neighbours=8, cluster_eps_mm=4.0, min_cluster_size=3,
                                 contact_mode="auto", precision_decimals=1,
                                 max_surface_distance_mm=15.0, geodesic_cache_sources=50,
                                 touch_scope="within_touch")
    out_csv, out_json = out_dir / f"{stem}_contact-interpolated.csv", out_dir / "report.json"
    counts = interpolate_block_contacts(csv, parquet, ply, _model(vertices), params, out_csv,
                                        out_json, session="S", block="block-order-01")
    assert (counts.interpolated, counts.onset, counts.offset) == (2, 1, 1)
    report = json.loads(out_json.read_text())
    assert report["gap_counts"]["empty_share_single_vertex"] == 0
    assert report["source_commit"] == "e4c2649" and report["params"]["k_neighbours"] == 8
    written = pd.read_csv(out_csv)
    original = pd.read_csv(csv)
    anchor_mask = original["frame_index"].notna()
    assert (written.loc[anchor_mask, "contact_points_interpolated"]
            == original.loc[anchor_mask, "contact_points"]).all()  # byte for byte
    anchor_depths = written.loc[anchor_mask, "contact_depths_interpolated"].tolist()
    assert anchor_depths == ["[]", "[-1.5]", "[-3.25]", "[-0.5 -2.0]", "[]"]
    assert report["depth"]["per_vertex_aggregate"] == "min"

    columns = read_review_columns(csv, out_csv)
    touches = touches_from_block(original, np.flatnonzero(anchor_mask.to_numpy()),
                                 session="S", block="block-order-01")
    render = RenderParams(sample_every_n_rows=3, playback_fps=30, cluster_eps=4.0,
                          min_cluster_size=3, colour_by="depth")
    clim = block_penetration_clim(parquet)
    assert clim == (0.5, 3.25)  # (-max(signed), -min(signed)) over the block's parquet
    requested = []

    def rgb(frame_index):
        requested.append(frame_index)
        return np.full((108, 192, 3), 40 * frame_index % 255, np.uint8)

    from postprocessing.contact_interpolation.review_touches import (
        block_touch_label, chapters_name, review_video_name,
    )

    label = block_touch_label(touches, _filename_labels(), "S block-order-01")
    assert label == "stroke_1-finger"
    video_path = out_dir / "videos" / review_video_name("block-order-01", label)
    chapters_path = out_dir / "videos" / chapters_name("block-order-01", label)
    colours = np.tile(np.array([[200, 170, 150]], np.uint8), (len(vertices), 1))
    video = render_block_video("S", "block-order-01", columns, touches, vertices, colours,
                               _old_camera(), clim, render, video_path, chapters_path, rgb,
                               VideoCut("all", None, 15))
    assert video.penetration_clim_mm == clim and video.colour_by == "depth"

    assert video.n_frames == 4 * 11 + 1  # first to last anchor: the whole block
    assert requested == sorted(requested) and set(requested) == {6, 7, 8, 9, 10}
    capture = cv2.VideoCapture(str(video_path))
    try:
        assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == video.n_frames
        ok, image = capture.read()
        assert ok and image.shape[1] > 2 * 480  # three panels side by side
    finally:
        capture.release()
    chapters = pd.read_csv(chapters_path)
    assert chapters["single_touch_id"].tolist() == [3]
    assert chapters.loc[0, "n_anchors"] == 3
    assert chapters.loc[0, "video_start"] == "00:00.4"  # video frame 11 at 30 fps


# ============================================================ depth field
# Phase 3b: interpolate_depth_field.py hardened to the contact tool's rules.

from postprocessing.contact_interpolation import (  # noqa: E402
    aggregate_by_key,
    interpolate_depth_table,
    load_depth_field,
    read_interpolated_depth_field,
    write_interpolated_depth_field,
)
from postprocessing.contact_interpolation import interpolate_depth_field as depth_module  # noqa: E402

DEPTH_PARAMS = dict(
    aggregate="min",
    contact_mode="single",
    cluster_eps=4.0,
    min_cluster_size=3,
    max_surface_distance_mm=15.0,
    source="synthetic-depth-block",
)
DEPTH_META = {
    "schema_version": "2",
    "coordinate_space": "rf_centered",
    "units": "mm",
    "sign_convention": "negative_is_penetrating",
    "produced_by": "compute_somatosensory_characteristics",
    "reference_ply": "S_forearm.ply",
    "reference_ply_vertex_count": "105",
    "dedup_epsilon": "0.5",
}


def _vid(x: int, y: int) -> int:
    """Vertex id of grid point (x, y) on the default ``_strip()``."""
    return y * 21 + x


def _depth_block(contacts, frames, vertices, lead: int = 0, tail: int = 0):
    """A depth table plus merged-CSV anchors and times, ROWS_PER_GAP rows apart.

    ``contacts`` holds, per anchor, a list of ``(vertex_id, signed_depth_mm)``.
    """
    n_rows = lead + (len(contacts) - 1) * (ROWS_PER_GAP + 1) + 1 + tail
    rows = lead + np.arange(len(contacts), dtype=np.int64) * (ROWS_PER_GAP + 1)
    records = [(f, v, d) for f, cs in zip(frames, contacts) for v, d in cs]
    f = np.array([r[0] for r in records], dtype=np.int32)
    v = np.array([r[1] for r in records], dtype=np.int32)
    d = np.array([r[2] for r in records], dtype=np.float64)
    xyz = vertices[v.astype(np.int64)].astype(np.float32).reshape(-1, 3)
    table = pd.DataFrame({"frame_index": f, "time_s": f / 30.0, "x": xyz[:, 0], "y": xyz[:, 1],
                          "z": xyz[:, 2], "signed_depth_mm": d, "vertex_id": v})
    times = np.arange(n_rows, dtype=np.float64) / 1000.0
    return table, rows, np.asarray(frames, dtype=np.int64), times


def _run_depth(table, rows, frames, times, vertices, **overrides):
    return interpolate_depth_table(table, rows, frames, times, _model(vertices),
                                   **{**DEPTH_PARAMS, **overrides})


def _write_depth_parquet(path, table, meta):
    import pyarrow as pa
    import pyarrow.parquet as pq

    arrow = pa.Table.from_pandas(table, preserve_index=False)
    pq.write_table(arrow.replace_schema_metadata(meta), path)


def test_aggregate_by_key_is_order_independent_bit_for_bit():
    rng = np.random.default_rng(7)
    keys = rng.integers(0, 20, 2000)
    values = rng.normal(size=2000) * 1e3
    for how in ("min", "max", "mean"):
        k1, v1 = aggregate_by_key(keys, values, how)
        perm = rng.permutation(len(keys))
        k2, v2 = aggregate_by_key(keys[perm], values[perm], how)
        np.testing.assert_array_equal(k1, k2)
        np.testing.assert_array_equal(v1.view(np.int64), v2.view(np.int64))  # bit for bit
    k, mean = aggregate_by_key(keys, values, "mean")
    expected = pd.Series(values).groupby(keys).mean()
    np.testing.assert_allclose(mean, expected.loc[k].to_numpy(), rtol=1e-12)


def test_depth_mean_is_order_independent_for_duplicates_and_converging_paths():
    vertices = _strip()
    # Duplicates at the start; three start vertices converge onto one end vertex.
    start = [(_vid(2, 1), -1.0), (_vid(2, 1), -2.5), (_vid(2, 2), -0.3),
             (_vid(2, 3), -1.7), (_vid(2, 2), -0.1)]
    end = [(_vid(6, 2), -4.0)]
    table, rows, frames, times = _depth_block([start, end], [0, 1], vertices, lead=2, tail=2)

    result, _, _ = _run_depth(table, rows, frames, times, vertices, aggregate="mean")
    shuffled = table.iloc[np.random.default_rng(3).permutation(len(table))].reset_index(drop=True)
    again, _, _ = _run_depth(shuffled, rows, frames, times, vertices, aggregate="mean")
    pd.testing.assert_frame_equal(result, again, check_exact=True)

    measured = result[result["is_measured"]].set_index("vertex_id")["signed_depth_mm"]
    assert measured[_vid(2, 1)] == pytest.approx(-1.75)
    assert measured[_vid(2, 2)] == pytest.approx(-0.2)
    # The last filled row: all three paths have reached the end vertex, and the
    # value is their mean, not a pairwise fold.
    last = result[result["row"] == rows[1] - 1]
    assert last["vertex_id"].tolist() == [_vid(6, 2)]
    t = ROWS_PER_GAP / (ROWS_PER_GAP + 1)
    expected = (1 - t) * np.mean([-1.75, -0.2, -1.7]) + t * -4.0
    assert last["signed_depth_mm"].iloc[0] == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("how, expected", [("min", -3.0), ("max", -1.0), ("mean", -2.0)])
def test_depth_duplicate_rows_aggregate(how, expected):
    vertices = _strip()
    v = _vid(5, 2)
    table, rows, frames, times = _depth_block([[(v, -1.0), (v, -3.0), (v, -2.0)]], [4], vertices)
    result, _, _ = _run_depth(table, rows, frames, times, vertices, aggregate=how)
    assert result["signed_depth_mm"].tolist() == [pytest.approx(expected)]


def test_depth_min_is_deepest_and_matches_the_viewer_rule():
    """min(signed) == -max(penetration), the np.maximum.at rule of stage_depth_field."""
    rng = np.random.default_rng(11)
    ids = rng.integers(0, 30, 500)
    signed = -rng.uniform(0, 8, 500)
    keys, deepest = aggregate_by_key(ids, signed, "min")
    penetration = np.full(30, -np.inf)
    np.maximum.at(penetration, ids, -signed)
    np.testing.assert_array_equal(deepest, -penetration[keys])


@pytest.mark.parametrize("change, message", [
    ({"units": None}, "no 'units'"),
    ({"units": "m"}, "units='m'"),
    ({"sign_convention": None}, "no 'sign_convention'"),
    ({"sign_convention": "positive_is_penetrating"}, "sign_convention="),
    ({"schema_version": "1"}, "schema_version"),
])
def test_depth_load_requires_units_sign_and_version(tmp_path, change, message):
    vertices = _strip()
    table, *_ = _depth_block([[(_vid(3, 2), -1.0)]], [0], vertices)
    meta = {k: v for k, v in {**DEPTH_META, **change}.items() if v is not None}
    path = tmp_path / "block-order-01_contact_depth_field.parquet"
    _write_depth_parquet(path, table, meta)
    with pytest.raises(ValueError, match=message):
        load_depth_field(path)


def test_depth_load_rejects_a_downcast_depth(tmp_path):
    vertices = _strip()
    table, *_ = _depth_block([[(_vid(3, 2), -1.0)]], [0], vertices)
    table["signed_depth_mm"] = table["signed_depth_mm"].astype(np.float32)
    path = tmp_path / "block-order-01_contact_depth_field.parquet"
    _write_depth_parquet(path, table, DEPTH_META)
    with pytest.raises(ValueError, match="signed_depth_mm"):
        load_depth_field(path)


def test_depth_vertex_id_out_of_range_raises():
    vertices = _strip()
    table, rows, frames, times = _depth_block([[(_vid(3, 2), -1.0)]], [0], vertices)
    table.loc[0, "vertex_id"] = len(vertices)
    with pytest.raises(ValueError, match=r"outside \[0, 105\)"):
        _run_depth(table, rows, frames, times, vertices)


def test_depth_contacting_frame_without_an_anchor_row_raises():
    vertices = _strip()
    table, rows, frames, times = _depth_block([[(_vid(3, 2), -1.0)], [(_vid(4, 2), -1.0)]],
                                              [0, 1], vertices)
    table.loc[1, "frame_index"] = 9
    with pytest.raises(ValueError, match="no anchor row"):
        _run_depth(table, rows, frames, times, vertices)


def test_depth_frame_spanning_two_csv_rows_raises():
    vertices = _strip()
    table, rows, _, times = _depth_block([[(_vid(3, 2), -1.0)], [(_vid(4, 2), -1.0)]],
                                         [0, 1], vertices)
    column = np.full(len(times), np.nan)
    column[rows] = 0  # frame 0 on two rows
    anchor_rows, anchor_frames = anchor_rows_from_frame_index(column, "synthetic")
    with pytest.raises(ValueError, match="not strictly increasing"):
        _run_depth(table, anchor_rows, anchor_frames, times, vertices)


def test_depth_non_finite_time_on_an_output_row_raises():
    # A NaN time between two timed rows is a hole in the nerve-recorded span
    # (Decision J), an infinite time is never a valid nerve time.
    vertices = _strip()
    table, rows, frames, times = _depth_block([[(_vid(3, 2), -1.0)], [(_vid(4, 2), -2.0)]],
                                              [0, 1], vertices)
    times[rows[0] + 5] = np.nan
    with pytest.raises(ValueError, match="inside the nerve-recorded span"):
        _run_depth(table, rows, frames, times, vertices)
    times[rows[0] + 5] = np.inf
    with pytest.raises(ValueError, match="nerve time is inf"):
        _run_depth(table, rows, frames, times, vertices)


def test_depth_point_off_its_vertex_raises():
    vertices = _strip()
    table, rows, frames, times = _depth_block([[(_vid(3, 2), -1.0)]], [0], vertices)
    table["x"] += np.float32(20.0)
    with pytest.raises(ValueError, match="not in the same coordinate space"):
        _run_depth(table, rows, frames, times, vertices)


def test_depth_the_four_gap_reasons_are_left_empty_and_counted():
    vertices = _strip()
    p, q = [(_vid(5, 2), -1.0)], [(_vid(6, 2), -2.0)]
    #          onset  interp interp  frame_skip  offset  no_contact
    contacts = [[], p, q, p, q, [], []]
    frames = [0, 1, 2, 3, 5, 6, 7]
    table, rows, anchor_frames, times = _depth_block(contacts, frames, vertices)

    result, counts, mode = _run_depth(table, rows, anchor_frames, times, vertices)

    assert counts.as_dict() == {"interpolated": 2, "onset": 1, "offset": 1, "frame_skip": 1,
                                "no_contact": 1, "touch_boundary": 0, "rows_interpolated": 2 * ROWS_PER_GAP,
                                "empty_share_single_vertex": 0, "no_nerve_time_rows": 0,
                                "no_nerve_time_anchors": 0}
    assert mode == "single"
    filled = set(result.loc[~result["is_measured"], "row"].tolist())
    expected = set(range(rows[1] + 1, rows[2])) | set(range(rows[2] + 1, rows[3]))
    assert filled == expected
    assert set(result.loc[result["is_measured"], "row"].tolist()) == set(rows[1:5].tolist())


def test_depth_nothing_to_fill_returns_no_mode():
    vertices = _strip()
    table, rows, frames, times = _depth_block([[(_vid(5, 2), -1.0)], []], [0, 1], vertices)
    result, counts, mode = _run_depth(table, rows, frames, times, vertices, contact_mode="auto")
    assert mode is None and counts.offset == 1 and result["is_measured"].all()


def test_depth_anchor_rows_carry_the_input_depths_verbatim():
    vertices = _strip()
    start = [(_vid(2, 2), -1.2345678901234567), (_vid(3, 2), -0.1), (_vid(2, 3), -7.000000000000001)]
    end = [(_vid(9, 2), -2.5), (_vid(10, 2), -0.3333333333333333)]
    table, rows, frames, times = _depth_block([start, end], [10, 11], vertices, lead=3, tail=4)

    result, _, _ = _run_depth(table, rows, frames, times, vertices)

    measured = result[result["is_measured"]]
    got = dict(zip(zip(measured["row"], measured["vertex_id"]), measured["signed_depth_mm"]))
    want = {(int(rows[k]), v): d for k, cs in enumerate([start, end]) for v, d in cs}
    assert got.keys() == want.keys()
    for key, depth in want.items():
        assert np.float64(got[key]).tobytes() == np.float64(depth).tobytes()  # byte for byte
    assert list(result.columns) == list(depth_module.OUTPUT_COLUMN_DTYPES)
    assert result.dtypes.to_dict() == depth_module.OUTPUT_COLUMN_DTYPES
    np.testing.assert_array_equal(result["time_nerve"], times[result["row"]])
    assert not ((result["row"] < rows[0]) | (result["row"] > rows[-1])).any()  # no extrapolation


def test_depth_interpolated_values_lie_between_the_anchor_depths():
    vertices = _strip()
    rng = np.random.default_rng(5)
    start_ids = [_vid(1, 1), _vid(2, 1), _vid(1, 2), _vid(2, 2), _vid(1, 3)]
    end_ids = [_vid(12, 2), _vid(13, 2), _vid(12, 3)]
    start = [(v, float(d)) for v, d in zip(start_ids, -rng.uniform(0.5, 3.0, len(start_ids)))]
    end = [(v, float(d)) for v, d in zip(end_ids, -rng.uniform(4.0, 9.0, len(end_ids)))]
    table, rows, frames, times = _depth_block([start, end], [0, 1], vertices)
    depths = [d for _, d in start + end]

    for how in ("min", "max", "mean"):
        result, counts, _ = _run_depth(table, rows, frames, times, vertices, aggregate=how)
        filled = result[~result["is_measured"]]
        assert counts.rows_interpolated == ROWS_PER_GAP == filled["row"].nunique()
        assert filled["signed_depth_mm"].between(min(depths), max(depths)).all()


def test_depth_single_path_blends_linearly_along_the_geodesic():
    vertices = _strip()
    a, b = _vid(0, 2), _vid(20, 2)
    table, rows, frames, times = _depth_block([[(a, -1.0)], [(b, -5.0)]], [0, 1], vertices)
    result, _, _ = _run_depth(table, rows, frames, times, vertices)
    filled = result[~result["is_measured"]]
    t = (filled["row"].to_numpy() - rows[0]) / (ROWS_PER_GAP + 1)
    np.testing.assert_allclose(filled["signed_depth_mm"], (1 - t) * -1.0 + t * -5.0, rtol=0, atol=1e-12)
    assert (np.diff(filled["signed_depth_mm"]) < 0).all()  # deeper as it slides
    assert (filled["y"] == 2.0).all() and (np.diff(filled["x"]) >= 0).all()  # on the geodesic


def test_interpolated_depth_writer_and_reader_contract(tmp_path):
    vertices = _strip()
    table, rows, frames, times = _depth_block([[(_vid(3, 2), -1.0)], [(_vid(8, 2), -2.0)]],
                                              [0, 1], vertices)
    result, counts, mode = _run_depth(table, rows, frames, times, vertices)
    meta = depth_module.build_output_metadata(
        DEPTH_META, interpolated_from="in.parquet", merged_csv="in.csv", n_csv_rows=len(times),
        params={"aggregate": "min"}, counts=counts, contact_mode=mode)
    assert meta["source_commit"] == "e4c2649" and meta["source_schema_version"] == "2"
    assert meta["sign_convention"] == "negative_is_penetrating" and meta["units"] == "mm"

    path = tmp_path / "out.parquet"
    write_interpolated_depth_field(result, meta, path)
    back, back_meta = read_interpolated_depth_field(path)
    pd.testing.assert_frame_equal(back, result, check_exact=True)
    assert back_meta == meta

    with pytest.raises(ValueError, match="dtype"):
        write_interpolated_depth_field(result.astype({"signed_depth_mm": np.float32}), meta, path)
    with pytest.raises(ValueError, match="zero-row"):
        write_interpolated_depth_field(result.iloc[:0], meta, path)
    import pyarrow.parquet as pq
    arrow = pq.read_table(path)
    pq.write_table(arrow.replace_schema_metadata({**meta, "schema_version": "99"}), path)
    with pytest.raises(ValueError, match="refusing to decode"):
        read_interpolated_depth_field(path)


def _depth_session(tmp_path, *, meta=None, time_column="time_nerve", csv_block="01"):
    """PLY + depth parquet + merged CSV on disk, for the CLI."""
    plyfile = pytest.importorskip("plyfile")
    vertices = _strip()
    ply = tmp_path / "S_forearm.ply"
    data = np.array([tuple(v) for v in vertices], dtype=[("x", "f8"), ("y", "f8"), ("z", "f8")])
    plyfile.PlyData([plyfile.PlyElement.describe(data, "vertex")]).write(str(ply))
    table, rows, frames, times = _depth_block([[(_vid(3, 2), -1.0)], [(_vid(8, 2), -2.0)]],
                                              [0, 1], vertices, lead=2, tail=2)
    parquet = tmp_path / "S_block-order-01_contact_depth_field_pca-xyz.parquet"
    _write_depth_parquet(parquet, table, DEPTH_META if meta is None else meta)
    frame_index = np.full(len(times), np.nan)
    frame_index[rows] = frames
    csv = tmp_path / f"S_block-order-{csv_block}_merged_data_pca-xyz.csv"
    pd.DataFrame({"frame_index": frame_index, time_column: times}).to_csv(csv, index=False)
    return ["--ply", str(ply), "--fields", str(parquet), "--merged", str(csv),
            "--outdir", str(tmp_path / "out"), "-k", "8"]


def test_depth_cli_writes_a_readable_parquet(tmp_path):
    assert depth_module.main(_depth_session(tmp_path)) == 0
    back, meta = read_interpolated_depth_field(
        tmp_path / "out" / "S_block-order-01_contact_depth_field_pca-xyz_interpolated.parquet")
    assert back["is_measured"].sum() == 2 and (~back["is_measured"]).sum() > 0
    assert meta["param_aggregate"] == "min" and meta["contact_mode"] in ("single", "multi")


@pytest.mark.parametrize("meta, message", [
    ({k: v for k, v in DEPTH_META.items() if k != "reference_ply_vertex_count"},
     "no 'reference_ply_vertex_count'"),
    ({**DEPTH_META, "reference_ply_vertex_count": "104"}, "104 vertices"),
])
def test_depth_cli_vertex_count_missing_or_mismatched_raises(tmp_path, meta, message):
    with pytest.raises(ValueError, match=message):
        depth_module.main(_depth_session(tmp_path, meta=meta))


def test_depth_cli_missing_time_column_raises(tmp_path):
    with pytest.raises(KeyError, match="time_nerve"):
        depth_module.main(_depth_session(tmp_path, time_column="time_kinect"))


def test_depth_cli_block_without_its_merged_csv_raises(tmp_path):
    with pytest.raises(SystemExit):
        depth_module.main(_depth_session(tmp_path, csv_block="02"))
    with pytest.raises(ValueError, match="block-order-NN"):
        depth_module.block_tag(tmp_path / "S_merged_data.csv")


# ============================================================ depth colouring
# Phase 3c: depth carried through the contact morph (Decision G), drawn in inferno.

def test_depth_blend_at_t0_and_t1_equals_the_endpoint_depths():
    from postprocessing.contact_interpolation.interpolate_contact_points import blend_path_depths

    source = np.array([-1.3, -0.1, -7.77])
    target = np.array([-2.9, -4.4, -0.03])
    blended = blend_path_depths(source, target, [0.0, 0.25, 1.0])
    np.testing.assert_array_equal(blended[:, 0], source)
    np.testing.assert_array_equal(blended[:, 2], target)
    np.testing.assert_array_equal(blended[:, 1], 0.75 * source + 0.25 * target)


def test_depth_single_path_blends_linearly_through_the_gap():
    vertices = _strip()
    frame = _block([_cell((0.0, 2.0, 0.0)), _cell((20.0, 2.0, 0.0))], [10, 11])
    result, _ = _run(frame, vertices)
    d0, d1 = _synthetic_depth(10, 0), _synthetic_depth(11, 0)
    for step in range(1, ROWS_PER_GAP + 1):
        t = step / (ROWS_PER_GAP + 1)
        np.testing.assert_array_equal(_depths_of(result, step), [(1 - t) * d0 + t * d1])


def test_interpolated_depths_stay_within_the_anchor_range():
    vertices = _strip()
    start = _cell(*[(x, y, 0.0) for x in (1.0, 2.0, 3.0) for y in (1.0, 2.0)])
    end = _cell(*[(x, y, 0.0) for x in (14.0, 15.0, 16.0, 17.0) for y in (2.0, 3.0)])
    frame = _block([start, end, start], [0, 1, 2])
    result, counts = _run(frame, vertices)
    assert counts.interpolated == 2
    measured = _measured_depths(frame, vertices)
    for k, (f0, f1) in enumerate([(0, 1), (1, 2)]):
        both = measured.signed_depth_mm[np.isin(measured.frame_index, [f0, f1])]
        for row in range(k * (ROWS_PER_GAP + 1) + 1, (k + 1) * (ROWS_PER_GAP + 1)):
            depths = _depths_of(result, row)
            points = parse_contact_points(result["contact_points_interpolated"].iloc[row])
            assert len(depths) == len(points) > 0
            assert both.min() <= depths.min() and depths.max() <= both.max()


def test_depth_deepest_wins_on_collisions_and_is_order_independent():
    """Two contacts converging on one vertex keep the deeper blend, whatever the order."""
    vertices = _strip(length=20, width=0)  # a line, 1 mm apart
    a, b, target = (0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (10.0, 0.0, 0.0)
    d_a, d_b, d_t = -1.0, -3.0, -2.0

    def run(order):
        points = [(a, d_a), (b, d_b)][::order]
        frame = _block([_cell(*[p for p, _ in points]), _cell(target)], [0, 1])
        measured = MeasuredDepths(np.array([0, 0, 1]),
                                  np.array([int(points[0][0][0]), int(points[1][0][0]), 10]),
                                  np.array([points[0][1], points[1][1], d_t]))
        result, _ = _run(frame, vertices, measured_depths=measured)
        return result

    forward, backward = run(1), run(-1)
    inner = slice(1, 1 + ROWS_PER_GAP)
    for column in ("contact_points_interpolated", "contact_depths_interpolated"):
        assert forward[column].iloc[inner].tolist() == backward[column].iloc[inner].tolist()
    last = ROWS_PER_GAP  # both paths have reached the target vertex
    assert parse_contact_points(forward["contact_points_interpolated"].iloc[last]) == [target]
    t = last / (ROWS_PER_GAP + 1)
    np.testing.assert_array_equal(_depths_of(forward, last), [(1 - t) * min(d_a, d_b) + t * d_t])


def test_anchor_depths_are_carried_verbatim():
    vertices = _strip()
    # Three points with a duplicate vertex: anchors keep every point's own depth.
    first = _cell((1.0, 2.0, 0.0), (1.04, 2.0, 0.0), (2.0, 2.0, 0.0))
    frame = _block([first, _cell((9.0, 2.0, 0.0))], [3, 4], lead=2)
    depths = np.array([-0.1234567890123, -2.5, -1e-7, -4.0])
    measured = MeasuredDepths(np.array([3, 3, 3, 4]),
                              np.array([_vid(1, 2), _vid(1, 2), _vid(2, 2), _vid(9, 2)]), depths)
    result, _ = _run(frame, vertices, measured_depths=measured)
    anchors = np.flatnonzero(frame["frame_index"].notna().to_numpy())
    np.testing.assert_array_equal(_depths_of(result, anchors[0]), depths[:3])  # bit for bit
    np.testing.assert_array_equal(_depths_of(result, anchors[1]), depths[3:])
    assert result["contact_depths_interpolated"].iloc[:anchors[0]].isna().all()


def test_depth_count_mismatch_raises():
    vertices = _strip()
    frame = _block([_cell((1.0, 2.0, 0.0), (2.0, 2.0, 0.0)), _cell((9.0, 2.0, 0.0))], [3, 4])
    measured = MeasuredDepths(np.array([3, 4]), np.array([_vid(1, 2), _vid(9, 2)]),
                              np.array([-1.0, -2.0]))
    with pytest.raises(ValueError, match="frame 3 has 2 contact point.*1 depth-field row"):
        _run(frame, vertices, measured_depths=measured)


def test_depth_vertex_id_misalignment_raises():
    vertices = _strip()
    frame = _block([_cell((1.0, 2.0, 0.0), (2.0, 2.0, 0.0)), _cell((9.0, 2.0, 0.0))], [3, 4])
    swapped = MeasuredDepths(np.array([3, 3, 4]), np.array([_vid(2, 2), _vid(1, 2), _vid(9, 2)]),
                             np.array([-1.0, -1.5, -2.0]))
    with pytest.raises(ValueError, match="not in the same order"):
        _run(frame, vertices, measured_depths=swapped)


def test_depth_row_on_a_frame_without_anchor_raises():
    vertices = _strip()
    frame = _block([_cell((1.0, 2.0, 0.0)), _cell((9.0, 2.0, 0.0))], [3, 4])
    measured = MeasuredDepths(np.array([3, 4, 5]), np.array([_vid(1, 2), _vid(9, 2), 0]),
                              np.array([-1.0, -2.0, -1.0]))
    with pytest.raises(ValueError, match="no anchor row"):
        _run(frame, vertices, measured_depths=measured)


def test_depth_cells_round_trip_and_reject_malformed_cells():
    from postprocessing.contact_interpolation import serialize_depths

    values = np.array([-0.1, -1.0000000000000002, -0.0, -6.510202])
    flat, offsets = parse_depth_cells([serialize_depths(values), "[]"], ["a", "b"])
    np.testing.assert_array_equal(flat, values)
    assert offsets.tolist() == [0, 4, 4]
    for bad in ("[-1.0 x]", "-1.0", np.nan, "[nan]"):
        with pytest.raises(ValueError, match="row 7"):
            parse_depth_cells([bad], ["row 7"])


def test_load_forearm_colours_reads_rgb_and_raises_without_it(tmp_path):
    plyfile = pytest.importorskip("plyfile")
    vertices = _strip(length=2, width=1)
    rgb = np.arange(len(vertices) * 3, dtype=np.uint8).reshape(-1, 3)
    coloured = np.array([tuple(v) + tuple(c) for v, c in zip(vertices, rgb)],
                        dtype=[("x", "f8"), ("y", "f8"), ("z", "f8"),
                               ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    path = tmp_path / "coloured.ply"
    plyfile.PlyData([plyfile.PlyElement.describe(coloured, "vertex")]).write(str(path))
    np.testing.assert_array_equal(load_forearm_colours(path), rgb)

    bare = np.array([tuple(v) for v in vertices], dtype=[("x", "f8"), ("y", "f8"), ("z", "f8")])
    path = tmp_path / "bare.ply"
    plyfile.PlyData([plyfile.PlyElement.describe(bare, "vertex")]).write(str(path))
    with pytest.raises(ValueError, match="lack colour properties"):
        load_forearm_colours(path)


def _render_one_touch(tmp_path, colour_by):
    """A two-anchor block rendered by render_block_review; returns (video, first frame)."""
    cv2 = pytest.importorskip("cv2")
    from postprocessing.contact_interpolation import serialize_depths
    from postprocessing.contact_interpolation.review_video import (
        RenderParams, render_block_review, whole_span_segments,
    )

    vertices = _strip()
    frame = _block([_cell((2.0, 2.0, 0.0), (3.0, 2.0, 0.0)), _cell((6.0, 2.0, 0.0))], [0, 1])
    result, _ = _run(frame, vertices)
    rows = np.flatnonzero(frame["frame_index"].notna().to_numpy())
    params = RenderParams(sample_every_n_rows=3, playback_fps=30, cluster_eps=4.0,
                          min_cluster_size=3, colour_by=colour_by)
    out = tmp_path / f"{colour_by}.mp4"
    video = render_block_review(
        out,
        original_cells=frame["contact_points"].to_numpy(dtype=object),
        interpolated_cells=result["contact_points_interpolated"].to_numpy(dtype=object),
        depth_cells=result["contact_depths_interpolated"].to_numpy(dtype=object),
        is_interpolated=result["contact_points_is_interpolated"].to_numpy(),
        time_s=np.arange(len(frame)) / 1000.0,
        anchor_rows=rows, anchor_frames=np.array([0, 1]),
        anchor_labels=["touch 1", "touch 1"],
        forearm_vertices=vertices,
        forearm_colours_rgb=np.tile(np.array([[210, 180, 160]], np.uint8), (len(vertices), 1)),
        camera=_old_camera(), penetration_clim_mm=(1.0, 2.0), block_line="S block",
        params=params, rgb_frame=None, segments=whole_span_segments(rows, 3),
    )
    capture = cv2.VideoCapture(str(out))
    try:
        ok, image = capture.read()
    finally:
        capture.release()
    assert ok
    return video, image


def test_both_colour_by_modes_render_a_frame(tmp_path):
    from postprocessing.contact_interpolation.review_video import (
        COLOUR_BAR_H, INFERNO_BGR, PATCH_COLORS, RING_COLORS, _draw_contacts, _make_view,
        _project, penetration_colours,
    )

    depth_video, depth_image = _render_one_touch(tmp_path, "depth")
    patch_video, patch_image = _render_one_touch(tmp_path, "patch")
    assert depth_video.n_frames == patch_video.n_frames == 12
    assert depth_image.shape[1] == patch_image.shape[1]
    assert depth_image.shape[0] == patch_image.shape[0] + COLOUR_BAR_H  # the colour bar

    # Fill colours, drawn without the lossy codec in between.
    pts = np.array([[5.0, 2.0, 0.0]])
    view = _make_view(_strip(), _old_camera())
    fill = penetration_colours(np.array([-2.0]), (1.0, 2.0))  # deepest end of the range
    assert fill == [tuple(int(c) for c in INFERNO_BGR[255])]
    centre = tuple(int(c) for c in _project(pts, view)[0][0])  # as _draw_points rounds
    for mode, palette in (("depth", RING_COLORS), ("patch", PATCH_COLORS)):
        canvas = np.full((480, 480, 3), 255, np.uint8)
        _draw_contacts(canvas, pts, view, [palette[0]], fill, mode)
        expected = fill[0] if mode == "depth" else palette[0]
        assert tuple(int(c) for c in canvas[centre[1], centre[0]]) == expected


# Decisions 52-53: the trail must not read as a contact or as a ring.
MIN_DELTA_E = 25.0  # CIE76 Delta E in CIELAB; the closest pre-existing pair is 28.6


def _lab(bgr_colours):
    cv2 = pytest.importorskip("cv2")
    bgr = np.asarray(bgr_colours, dtype=np.float32).reshape(-1, 1, 3) / 255.0
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2Lab).reshape(-1, 3).astype(np.float64)


def _min_delta_e(colour, others):
    return float(np.sqrt(((_lab([colour]) - _lab(others)) ** 2).sum(axis=1)).min())


def test_trail_and_ring_colours_are_distinct_from_inferno_and_each_other():
    from postprocessing.contact_interpolation.review_video import (
        INFERNO_BGR, RING_COLORS, TRAIL_COLOR,
    )

    assert (150, 150, 150) not in RING_COLORS  # the old trail grey
    assert TRAIL_COLOR not in RING_COLORS
    assert len(set(RING_COLORS)) == len(RING_COLORS)
    assert _min_delta_e(TRAIL_COLOR, INFERNO_BGR) >= MIN_DELTA_E
    assert _min_delta_e(TRAIL_COLOR, RING_COLORS) >= MIN_DELTA_E
    for i, ring in enumerate(RING_COLORS):
        assert _min_delta_e(ring, INFERNO_BGR) >= MIN_DELTA_E, ring
        others = RING_COLORS[:i] + RING_COLORS[i + 1:]
        assert _min_delta_e(ring, others) >= MIN_DELTA_E, ring


def test_trail_is_blended_over_the_forearm_at_partial_opacity():
    from postprocessing.contact_interpolation.review_video import (
        PANEL, TRAIL_ALPHA, TRAIL_COLOR, _blend_trail,
    )

    assert 0.0 < TRAIL_ALPHA < 1.0
    base = np.full((PANEL, PANEL, 3), 200, np.uint8)
    mask = np.zeros((PANEL, PANEL), np.uint8)
    mask[10, 10] = 255
    out = _blend_trail(base, mask)
    expected = np.round(200 * (1 - TRAIL_ALPHA) + np.array(TRAIL_COLOR) * TRAIL_ALPHA)
    np.testing.assert_array_equal(out[10, 10], expected.astype(np.uint8))
    np.testing.assert_array_equal(out[11, 11], base[11, 11])  # no trail, forearm untouched


@pytest.mark.parametrize("value, text", [(-0.0, "0.00"), (-0.004, "0.00"), (0.004, "0.00"),
                                         (-0.005, "-0.01"), (-0.2, "-0.20"), (6.5, "6.50")])
def test_colour_bar_limit_never_prints_negative_zero(value, text):
    from postprocessing.contact_interpolation.review_video import _limit_text

    assert _limit_text(value) == text


def test_colour_bar_strip_prints_no_negative_zero(monkeypatch):
    from postprocessing.contact_interpolation import review_video

    texts = []
    real_put_text = review_video.cv2.putText

    def recording_put_text(image, text, *args, **kwargs):
        texts.append(text)
        return real_put_text(image, text, *args, **kwargs)

    monkeypatch.setattr(review_video.cv2, "putText", recording_put_text)
    clim = (-0.001, 6.5)  # as -max(signed) with a tiny positive signed depth
    review_video.colour_bar_strip(1000, clim)
    assert "-0.00" not in texts and "0.00" in texts and "6.50" in texts


def test_interpolated_panel_title_is_a_single_label(tmp_path, monkeypatch):
    from postprocessing.contact_interpolation import review_video

    titles = []
    real_title = review_video._title
    monkeypatch.setattr(review_video, "_title",
                        lambda canvas, text: (titles.append(text), real_title(canvas, text))[1])
    video, _ = _render_one_touch(tmp_path, "depth")
    assert titles.count("INTERPOLATED") == video.n_frames
    assert not any(t.startswith("INTERPOLATED (") for t in titles)


def test_render_params_reject_an_unknown_colour_by():
    from postprocessing.contact_interpolation.review_video import RenderParams

    with pytest.raises(ValueError, match="colour_by"):
        RenderParams(sample_every_n_rows=3, playback_fps=30, cluster_eps=4.0,
                     min_cluster_size=3, colour_by="jet")


def test_colour_bar_spans_the_block_range_and_depths_outside_it_raise():
    from postprocessing.contact_interpolation.review_tasks import penetration_clim
    from postprocessing.contact_interpolation.review_video import (
        COLOUR_BAR_W, INFERNO_BGR, colour_bar_strip, penetration_colours,
    )

    signed = np.array([-0.0, -6.5, -2.0, -3.25])
    clim = penetration_clim(signed, "block")
    assert clim == (0.0, 6.5)  # (-max(signed), -min(signed)), fixed for the block
    strip = colour_bar_strip(1000, clim)
    row = strip[20].astype(int)
    first = np.flatnonzero((row == INFERNO_BGR[0]).all(axis=1))[0]
    last = np.flatnonzero((row == INFERNO_BGR[255]).all(axis=1))[-1]
    assert last - first == COLOUR_BAR_W - 1  # shallow end .. deep end of the range
    assert penetration_colours(np.array([-0.0, -6.5]), clim) == [
        tuple(int(c) for c in INFERNO_BGR[0]), tuple(int(c) for c in INFERNO_BGR[255])]
    with pytest.raises(ValueError, match="outside the block's colour range"):
        penetration_colours(np.array([-7.0]), clim)
    with pytest.raises(ValueError, match="colour range is empty"):
        penetration_clim(np.array([-1.0, -1.0]), "block")


# ================================================= nerve-recorded span
# Decision J: rows without a nerve time (a head or tail of the block) are left
# out with their anchors, counted; a hole inside the span raises.

def _times_without_nerve(n_rows: int, head: int = 0, tail: int = 0) -> np.ndarray:
    """1 kHz times, NaN on the first ``head`` and the last ``tail`` rows."""
    times = np.arange(n_rows, dtype=np.float64) / 1000.0
    times[:head] = np.nan
    times[n_rows - tail:] = np.nan
    return times


def _anchor_row(k: int, lead: int = 0) -> int:
    return lead + k * (ROWS_PER_GAP + 1)


def test_nan_tail_excludes_its_anchors_and_forms_no_gap_into_it():
    vertices = _strip()
    p, q = _cell((5.0, 2.0, 0.0)), _cell((6.0, 2.0, 0.0))
    frame = _block([p, q, p, q], [0, 1, 2, 3], tail=4)
    tail = len(frame) - (_anchor_row(3) - 9)  # anchor 3 and the 9 rows before it
    times = _times_without_nerve(len(frame), tail=tail)

    result, counts = _run(frame, vertices, times=times)

    assert len(result) == len(frame) and result.index.equals(frame.index)
    assert counts.as_dict() == {"interpolated": 2, "onset": 0, "offset": 0, "frame_skip": 0,
                                "no_contact": 0, "touch_boundary": 0, "rows_interpolated": 2 * ROWS_PER_GAP,
                                "empty_share_single_vertex": 0, "no_nerve_time_rows": tail,
                                "no_nerve_time_anchors": 1}
    flags = result["contact_points_is_interpolated"].to_numpy()
    assert not flags[_anchor_row(2):].any()  # no gap into the tail
    excluded = _anchor_row(3)
    assert pd.isna(result["contact_points_interpolated"].iloc[excluded])
    assert pd.isna(result["contact_depths_interpolated"].iloc[excluded])
    assert result["contact_points_interpolated"].iloc[_anchor_row(2)] == p  # kept anchor


def test_nan_head_excludes_its_anchors_and_forms_no_gap_into_it():
    vertices = _strip()
    p, q = _cell((5.0, 2.0, 0.0)), _cell((6.0, 2.0, 0.0))
    frame = _block([p, q, p, q], [0, 1, 2, 3], lead=3)
    head = _anchor_row(0, lead=3) + 5  # the lead rows, anchor 0 and 4 rows after it
    times = _times_without_nerve(len(frame), head=head)

    result, counts = _run(frame, vertices, times=times)

    assert len(result) == len(frame)
    assert (counts.interpolated, counts.rows_interpolated) == (2, 2 * ROWS_PER_GAP)
    assert (counts.no_nerve_time_rows, counts.no_nerve_time_anchors) == (head, 1)
    flags = result["contact_points_is_interpolated"].to_numpy()
    assert not flags[:_anchor_row(1, lead=3) + 1].any()  # no gap out of the head
    assert flags[_anchor_row(1, lead=3) + 1:_anchor_row(3, lead=3)].sum() == 2 * ROWS_PER_GAP
    assert pd.isna(result["contact_points_interpolated"].iloc[_anchor_row(0, lead=3)])


def test_nan_hole_inside_the_nerve_span_raises():
    from postprocessing.contact_interpolation import clip_anchors_to_nerve_span

    vertices = _strip()
    p, q = _cell((5.0, 2.0, 0.0)), _cell((6.0, 2.0, 0.0))
    frame = _block([p, q, p], [0, 1, 2])
    times = _times_without_nerve(len(frame))
    times[40:45] = np.nan
    with pytest.raises(ValueError, match="inside the nerve-recorded span"):
        _run(frame, vertices, times=times)
    rows, frames = anchor_rows_from_frame_index(frame["frame_index"], "b")
    with pytest.raises(ValueError, match="none of the"):
        clip_anchors_to_nerve_span(np.full(len(frame), np.nan), rows, frames, "b")


def test_depth_field_nan_tail_excludes_its_anchors_and_depth_rows():
    vertices = _strip()
    p, q = [(_vid(5, 2), -1.0)], [(_vid(6, 2), -2.0)]
    table, rows, frames, times = _depth_block([p, q, p, q], [0, 1, 2, 3], vertices, tail=4)
    tail = len(times) - int(rows[3])
    times[int(rows[3]):] = np.nan

    result, counts, _ = _run_depth(table, rows, frames, times, vertices)

    assert (counts.interpolated, counts.no_nerve_time_rows, counts.no_nerve_time_anchors) == (
        2, tail, 1)
    assert np.isfinite(result["time_nerve"]).all()
    assert result["row"].max() == rows[2]  # nothing from, or towards, the tail
    times[5] = np.nan  # a hole inside the span
    with pytest.raises(ValueError, match="inside the nerve-recorded span"):
        _run_depth(table, rows, frames, times, vertices)


def test_clip_touches_omits_and_truncates():
    from postprocessing.contact_interpolation.review_touches import clip_touches_to_anchor_rows

    specs = [(1.0, "tap", "whole hand", 9.0, "light", 1, 2),
             (2.0, "tap", "whole hand", 9.0, "light", 2, 3),
             (3.0, "tap", "whole hand", 9.0, "light", 3, 2)]
    _, rows = _labelled_block(specs)
    kept, n_omitted, n_truncated = clip_touches_to_anchor_rows(_touches(specs), rows[:3])
    assert [t.single_touch_id for t in kept] == [1, 2]
    assert (n_omitted, n_truncated) == (1, 1)
    np.testing.assert_array_equal(kept[1].anchor_rows, rows[2:3])


def test_review_render_covers_the_nerve_span_only(tmp_path):
    pytest.importorskip("cv2")
    from postprocessing.contact_interpolation.review_tasks import (
        CONTACT_COL, DEPTH_COL, FRAME_COL, INTERPOLATED_COL, IS_INTERPOLATED_COL, TIME_COL,
        render_block_video,
    )
    from postprocessing.contact_interpolation.review_touch_filter import VideoCut
    from postprocessing.contact_interpolation.review_touches import (
        format_video_time, touches_from_block,
    )
    from postprocessing.contact_interpolation.review_video import (
        RenderParams, aligned_sample_rows,
    )

    vertices = _strip()
    cells = [_cell((float(x), 2.0, 0.0)) for x in (2, 3, 4, 5, 6, 7)]
    frame = _block(cells, [0, 1, 2, 3, 4, 5], tail=3)
    anchors = np.array([_anchor_row(k) for k in range(6)])
    times = _times_without_nerve(len(frame), tail=len(frame) - (anchors[3] + 1))
    result, counts = _run(frame, vertices, times=times)
    assert counts.no_nerve_time_anchors == 2

    # Touch 1: anchors 0-1; touch 2: anchors 2-4 (4 lies in the tail); touch 3: anchor 5.
    touch_of = {0: 1.0, 1: 1.0, 2: 2.0, 3: 2.0, 4: 2.0, 5: 3.0}
    frame["single_touch_id"] = np.nan
    for k, tid in touch_of.items():
        frame.loc[anchors[k], "single_touch_id"] = tid
    is_anchor = frame["frame_index"].notna()
    for column, value in (("type_metadata", "tap"), ("contact_area_metadata", "one finger tip"),
                          ("speed_metadata", 9.0), ("force_metadata", "light"),
                          ("trial_id", 1.0)):
        frame[column] = np.where(is_anchor, value, None)
    touches = touches_from_block(frame, anchors, session="S", block="block-order-01")
    columns = pd.DataFrame({
        TIME_COL: times, FRAME_COL: frame["frame_index"].to_numpy(),
        CONTACT_COL: frame["contact_points"].to_numpy(dtype=object),
        INTERPOLATED_COL: result["contact_points_interpolated"].to_numpy(dtype=object),
        DEPTH_COL: result["contact_depths_interpolated"].to_numpy(dtype=object),
        IS_INTERPOLATED_COL: result["contact_points_is_interpolated"].to_numpy(dtype=bool),
    })
    render = RenderParams(sample_every_n_rows=3, playback_fps=30, cluster_eps=4.0,
                          min_cluster_size=3, colour_by="depth")
    chapters_path = tmp_path / "chapters.csv"
    colours = np.tile(np.array([[200, 170, 150]], np.uint8), (len(vertices), 1))
    video = render_block_video("S", "block-order-01", columns, touches, vertices, colours,
                               _old_camera(), (0.5, 3.0), render, tmp_path / "v.mp4", chapters_path,
                               None, VideoCut("all", None, 15))

    expected_rows = aligned_sample_rows(anchors[:4], 3)
    np.testing.assert_array_equal(video.sampled_rows, expected_rows)  # first to last timed anchor
    chapters = pd.read_csv(chapters_path)
    assert chapters["single_touch_id"].tolist() == [1, 2]  # touch 3 lies in the tail
    assert chapters.loc[1, "n_anchors"] == 2  # touch 2 truncated to anchors 2-3
    assert chapters.loc[1, "video_end"] == format_video_time(len(expected_rows) / 30.0)


# ============================================================ Phase 4
# Testing Plan items not covered above: parser parity, patch merge/split,
# a single-frame touch between empty frames, whole-hand mode detection, and a
# single-forearm session whose stage paths resolve.

# ------------------------------------------------------------ parser parity

PARITY_CELLS = [
    "[]",
    "[ ]",
    "[[1.0 2.0 3.0]]",
    "[[-1.5 0.25 1e1]\n [4, 5, 6]]",
    "[[ 20.00 2.0 0.0 ] [19.0 2.0 0.0]]",
    "[[1.2345678 -0.0 3e-3] [-12.5 7.25 -0.1]]",
    "  [[0.1 0.2 0.3]]  ",
]


@pytest.mark.parametrize("cell", PARITY_CELLS)
def test_parser_matches_the_pipeline_parser_on_well_formed_cells(cell):
    """Haonan's hardened parser reads every well-formed cell as the pipeline does."""
    transformer = pytest.importorskip(
        "preprocessing.forearm_extraction.registration.csv_spatial_transformer")
    assert parse_contact_points(cell) == transformer.parse_contact_points(cell)
    coords, offsets = parse_contact_point_cells([cell])
    expected = np.array(transformer.parse_contact_points(cell), dtype=np.float64).reshape(-1, 3)
    np.testing.assert_array_equal(coords[offsets[0]:offsets[1]], expected)


def test_parser_reads_what_the_pipeline_serialiser_writes():
    transformer = pytest.importorskip(
        "preprocessing.forearm_extraction.registration.csv_spatial_transformer")
    cell = transformer.serialize_contact_points([(1.25, -3.0, 0.5), (10.0, 20.04, -7.96)])
    assert parse_contact_points(cell) == transformer.parse_contact_points(cell)


@pytest.mark.parametrize("cell", ["[[1.0 2.0]]", "[[1.0 2.0 x]]", np.nan])
def test_parser_raises_where_the_pipeline_parser_skips(cell):
    """The one intended difference: a malformed cell raises instead of being dropped."""
    transformer = pytest.importorskip(
        "preprocessing.forearm_extraction.registration.csv_spatial_transformer")
    assert transformer.parse_contact_points(cell) == []
    with pytest.raises(ValueError):
        parse_contact_points(cell)


# ------------------------------------------------------- patch merge / split

def _line_model():
    """A line of 41 vertices 1 mm apart: vertex id == x coordinate."""
    vertices = _strip(length=40, width=0)
    return vertices, _model(vertices)


def _xs(*xs):
    return [(float(x), 0.0, 0.0) for x in xs]


def test_patch_merge_keeps_each_finger_on_its_own_side():
    from postprocessing.contact_interpolation.surface_morph import morph_paths

    vertices, model = _line_model()
    left, right = {0, 1, 2}, {10, 11, 12}
    # Two fingers (x = 0..2 and 10..12) merge into one patch (x = 4..8). The
    # merged patch is divided on the geodesic nearest-cluster boundary: 4-6 go
    # to the left finger (6 is a tie, resolved to the first claimant), 7-8 to
    # the right one.
    morph = morph_paths(vertices, model.geodesics, model.tree,
                        _xs(0, 1, 2, 10, 11, 12), _xs(4, 5, 6, 7, 8), cluster_eps=4.0)

    assert morph.empty_share_single_vertex == 0
    assert {path[0] for path in morph.paths} == left | right
    assert {path[-1] for path in morph.paths} == {4, 5, 6, 7, 8}
    for path in morph.paths:
        if path[0] in left:
            assert max(path) <= 6, path  # never enters the right finger's share
        else:
            assert min(path) >= 7, path


def test_patch_split_keeps_each_finger_on_its_own_side():
    from postprocessing.contact_interpolation.surface_morph import morph_paths

    vertices, model = _line_model()
    left, right = {0, 1, 2}, {10, 11, 12}
    morph = morph_paths(vertices, model.geodesics, model.tree,
                        _xs(4, 5, 6, 7, 8), _xs(0, 1, 2, 10, 11, 12), cluster_eps=4.0)

    assert morph.empty_share_single_vertex == 0
    assert {path[-1] for path in morph.paths} == left | right
    for path in morph.paths:
        if path[-1] in left:
            assert path[0] <= 6 and max(path) <= 6, path
        else:
            assert path[0] >= 7 and min(path) >= 7, path


def test_two_fingers_moving_never_fill_the_gap_between_them():
    vertices, _ = _line_model()
    before = _cell(*_xs(0, 1, 2, 20, 21, 22))
    after = _cell(*_xs(3, 4, 5, 23, 24, 25))
    frame = _block([before, after], [0, 1])

    result, counts = _run(frame, vertices, contact_mode="multi")

    assert counts.interpolated == 1
    for cell in result["contact_points_interpolated"].iloc[1:1 + ROWS_PER_GAP]:
        xs = np.array([p[0] for p in parse_contact_points(cell)])
        assert ((xs <= 5) | (xs >= 20)).all(), cell  # nothing between the fingers
        assert (xs <= 5).any() and (xs >= 20).any(), cell  # both fingers still present


# ------------------------------------------------------ single-frame touch

def test_single_frame_touch_between_empty_frames_is_left_unfilled():
    frame = _block(["[]", _cell((5.0, 2.0, 0.0)), "[]"], [0, 1, 2], lead=3, tail=3)

    result, counts = _run(frame, _strip())

    assert (counts.interpolated, counts.onset, counts.offset) == (0, 1, 1)
    assert counts.rows_interpolated == 0
    assert not result["contact_points_is_interpolated"].any()
    anchors = frame.index[frame["frame_index"].notna()]
    assert result["contact_points_interpolated"][anchors[1]] == frame["contact_points"][anchors[1]]
    off_anchor = ~frame["frame_index"].notna().to_numpy()
    assert result["contact_points_interpolated"][off_anchor].isna().all()


# ---------------------------------------------- whole-hand mode detection

def _two_fingers():
    return _xs(0, 1, 2, 20, 21, 22)


def test_detect_contact_mode_whole_hand_is_multi():
    from postprocessing.contact_interpolation.surface_morph import detect_contact_mode

    one_finger = _xs(0, 1, 2, 3)
    assert detect_contact_mode([_two_fingers()] * 10, 4.0, 3) == "multi"
    assert detect_contact_mode([one_finger] * 10, 4.0, 3) == "single"
    # A whole hand collapses to one patch at the start and end of a tap; the
    # block stays multi while >= 25 % of its contacting frames hold >= 2 patches.
    assert detect_contact_mode([_two_fingers()] * 3 + [one_finger] * 7, 4.0, 3) == "multi"
    assert detect_contact_mode([_two_fingers()] * 2 + [one_finger] * 8, 4.0, 3) == "single"
    # Empty frames are not inspected.
    assert detect_contact_mode([[]] * 50 + [_two_fingers()], 4.0, 3) == "multi"
    with pytest.raises(ValueError, match="cannot detect the contact mode"):
        detect_contact_mode([[], []], 4.0, 3)


def test_auto_mode_detects_a_whole_hand_block_as_multi(caplog):
    import logging

    vertices = _strip(length=40, width=0)
    two_fingers = _cell(*_xs(0, 1, 2, 20, 21, 22))
    one_patch_far_right = _cell(*_xs(30, 31, 32))
    frame = _block([two_fingers, one_patch_far_right, two_fingers], [0, 1, 2])

    with caplog.at_level(logging.INFO):
        auto, auto_counts = _run(frame, vertices, contact_mode="auto")
    multi, multi_counts = _run(frame, vertices, contact_mode="multi")
    _, single_counts = _run(frame, vertices, contact_mode="single")

    assert "-> multi" in caplog.text
    assert auto_counts == multi_counts
    assert auto_counts.empty_share_single_vertex == 2  # only the multi path splits patches
    assert single_counts.empty_share_single_vertex == 0
    pd.testing.assert_frame_equal(auto, multi)


# --------------------------------------------- single-forearm session paths

def _load_script(monkeypatch, name: str, relative: str):
    """Import a workflow script by path, with the stubbed ``utils`` root filled in.

    conftest stubs the ``utils`` package root, so the names the scripts import
    from it are set to placeholders; only the path logic is exercised here.
    """
    import importlib.util
    import sys
    from pathlib import Path

    utils = sys.modules["utils"]
    for attribute in ("DagConfigHandler", "TaskExecutor", "path_tools"):
        monkeypatch.setattr(utils, attribute, object(), raising=False)
    path = Path(__file__).resolve().parents[1] / "scripts" / relative
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("stage", ["rf_centered", "pca_calibrated"])
def test_single_forearm_session_stage_paths_resolve(tmp_path, monkeypatch, stage):
    """A session with one forearm (no unified registered PLY, ICP skipped).

    fetch_forearm_of_reference names the forearm ``<session>_forearm.ply``
    whichever PLY it found, and every later stage keeps that name, which is
    the name the review workflow looks for.
    """
    from pathlib import Path
    from types import SimpleNamespace

    fetch = _load_script(monkeypatch, "_ci_fetch_forearm",
                         "_5_postprocessing/fetch_forearm_of_reference.py")
    review = _load_script(monkeypatch, "_ci_review_script", "contact_interpolation_review.py")

    session = "2099-01-01_ST99-01"
    processed = tmp_path / "2_processed" / session
    merged = tmp_path / "3_merged" / session
    forearm_dir = processed / "forearm_pointclouds"
    forearm_dir.mkdir(parents=True)
    # The session's only forearm snapshot: one metadata entry and its
    # _with_normals PLY (no unified PLY), as fetch_forearm_of_reference requires.
    import json
    (forearm_dir / f"{session}_arm_roi_metadata.json").write_text(json.dumps([{
        "video_filename": f"{session}_semicontrolled_block-order01_kinect.mp4",
        "frame_id": 7,
        "region_of_interest": {"top_left_corner": {"x": 0, "y": 0},
                               "bottom_right_corner": {"x": 1, "y": 1}},
        "frame_width": 2, "frame_height": 2, "fps": 30.0, "nframes": 10,
        "fourcc_str": "fmp4"}]))
    (forearm_dir / f"{session}_semicontrolled_block-order01_kinect_frame_0007_with_normals.ply"
     ).write_bytes(b"ply")
    config = SimpleNamespace(
        session_id=session, block_id="block-order-01",
        session_processed_output_dir=processed, session_merged_output_dir=merged,
        video_primary_output_dir=tmp_path / "1_primary",
        source_video=Path(f"{session}_semicontrolled_block-order01_kinect.mkv"),
    )

    fetched = fetch.fetch_forearm_of_reference([config], merged / "forearm_source")
    assert fetched.name == f"{session}_forearm.ply"

    # The later stages write the forearm under the fetched name.
    (merged / f"forearm_{stage}").mkdir()
    (merged / f"forearm_{stage}" / fetched.name).write_bytes(b"ply")
    blocks = merged / f"blocks_{stage}"
    blocks.mkdir()
    csv = blocks / f"{session}_semicontrolled_block-order-01_merged_data_pca-xyz.csv"
    csv.write_text("frame_index\n")
    parquet = blocks / f"{session}_semicontrolled_block-order-01_contact_depth_field_pca-xyz.parquet"
    parquet.write_bytes(b"")

    inputs = review.resolve_session_inputs(session, [config], stage, include_rgb=False,
                                  source="review_interpolation")

    assert inputs.forearm_ply == merged / f"forearm_{stage}" / fetched.name
    assert [(b.block, b.csv, b.parquet) for b in inputs.blocks] == [
        ("block-order-01", csv, parquet)]
    assert inputs.output_dir == merged / "contact_interpolation_review"

    parquet.unlink()
    with pytest.raises(FileNotFoundError, match="contact_depth_field_pca-xyz.parquet"):
        review.resolve_session_inputs(session, [config], stage, include_rgb=False,
                                  source="review_interpolation")


# ============================================================ Decision K
# Per-session review camera from the reference forearm (review_camera.py).

def _dome_patch(normal_sign: float = 1.0) -> np.ndarray:
    """A flat-ish patch, long along x (60 mm), 20 mm along y, bulging towards
    ``normal_sign * z`` (<= 2 mm): its least-variance axis is z."""
    xs, ys = np.meshgrid(np.linspace(-30, 30, 61), np.linspace(-10, 10, 21))
    zs = normal_sign * 2.0 * (1 - (ys / 10.0) ** 2)
    return np.column_stack([xs.ravel(), ys.ravel(), zs.ravel()])


def _abs_dot(a, b) -> float:
    return abs(float((np.asarray(a) * np.asarray(b)).sum()))


def test_auto_pca_camera_looks_along_the_normal_with_the_long_axis_horizontal():
    pytest.importorskip("cv2")
    from postprocessing.contact_interpolation.review_camera import auto_pca_camera
    from postprocessing.contact_interpolation.review_video import _make_view, _project

    patch = _dome_patch()
    contacts = np.array([[10.0, 0.0, 2.0], [12.0, 1.0, 2.0]])  # on the crown, right of centre
    camera = auto_pca_camera(patch, contacts)
    assert _abs_dot(camera.forward, [0, 0, 1]) == pytest.approx(1.0)  # view along the normal
    assert _abs_dot(camera.right, [1, 0, 0]) == pytest.approx(1.0)    # long axis horizontal
    assert _abs_dot(camera.up, [0, 1, 0]) == pytest.approx(1.0)       # second axis up

    # In pixels: the long axis runs horizontally across most of the panel.
    view = _make_view(patch, camera)
    px, _ = _project(np.array([[-30.0, 0.0, 0.0], [30.0, 0.0, 0.0]]), view)
    assert abs(px[0, 1] - px[1, 1]) < 1e-6 and abs(px[1, 0] - px[0, 0]) > 300


@pytest.mark.parametrize("bulge", [1.0, -1.0])
def test_auto_pca_camera_sits_on_the_contact_side(bulge):
    from postprocessing.contact_interpolation.review_camera import auto_pca_camera

    patch = _dome_patch(bulge)  # crown towards bulge * z
    contacts = np.array([[5.0, 0.0, 2.0 * bulge], [-3.0, 0.5, 1.9 * bulge]])
    camera = auto_pca_camera(patch, contacts)
    toward_viewer = -camera.forward
    assert float(toward_viewer[2]) == pytest.approx(bulge)  # camera on the contact side
    # The contact centroid lies on the right half of the image.
    offset = contacts.mean(axis=0) - patch.mean(axis=0)
    assert float((offset * camera.right).sum()) > 0
    # A proper rotation: right x forward = up (no mirror image).
    r, f = camera.right, camera.forward
    cross = np.array([r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2],
                      r[0] * f[1] - r[1] * f[0]])
    np.testing.assert_allclose(cross, camera.up, atol=1e-12)


def test_auto_pca_camera_is_deterministic_and_order_independent():
    from postprocessing.contact_interpolation.review_camera import auto_pca_camera

    patch = _dome_patch()
    contacts = np.array([[10.0, 0.0, 2.0], [12.0, 1.0, 2.0]])
    first = auto_pca_camera(patch, contacts).rotation
    np.testing.assert_array_equal(first, auto_pca_camera(patch.copy(), contacts.copy()).rotation)
    order = np.random.default_rng(0).permutation(len(patch))
    np.testing.assert_allclose(first, auto_pca_camera(patch[order], contacts[::-1]).rotation,
                               atol=1e-9)


def test_auto_pca_camera_raises_without_a_side_or_axes():
    from postprocessing.contact_interpolation.review_camera import auto_pca_camera

    patch = _dome_patch()
    centroid = patch.mean(axis=0)
    with pytest.raises(ValueError, match="fitted plane"):
        auto_pca_camera(patch, (centroid + [10.0, 0.0, 0.0])[None, :])
    with pytest.raises(ValueError, match="long axis"):
        auto_pca_camera(patch, (centroid + [0.0, 0.0, 1.0])[None, :])
    square = np.column_stack([np.repeat(np.arange(5.0), 5), np.tile(np.arange(5.0), 5),
                              np.zeros(25)])
    with pytest.raises(ValueError, match="not distinct"):
        auto_pca_camera(square, np.array([[3.0, 1.0, 0.5]]))
    with pytest.raises(ValueError, match="contact points"):
        auto_pca_camera(patch, np.empty((0, 3)))


def test_camera_from_elev_azim_matches_the_pre_k_renderer():
    from postprocessing.contact_interpolation.review_camera import ReviewCamera

    camera = _old_camera()
    e, a = np.radians(22.0), np.radians(-58.0)
    expected = np.array([[np.cos(a), -np.sin(a), 0.0],
                         [np.cos(e) * np.sin(a), np.cos(e) * np.cos(a), -np.sin(e)],
                         [np.sin(e) * np.sin(a), np.sin(e) * np.cos(a), np.cos(e)]])
    np.testing.assert_allclose(camera.rotation, expected)
    with pytest.raises(ValueError, match="reflection"):
        ReviewCamera(np.diag([1.0, 1.0, -1.0]))
    with pytest.raises(ValueError, match="orthonormal"):
        ReviewCamera(np.diag([1.0, 2.0, 1.0]))


def test_camera_options_override_is_honoured():
    from postprocessing.contact_interpolation.review_camera import CameraOptions

    options = CameraOptions.from_options(
        {"mode": "auto_pca", "overrides": {"S1": {"elev_deg": 22.0, "azim_deg": -58}}}, "camera")
    assert options.mode == "auto_pca"
    assert options.override_for("S1") == (22.0, -58.0)
    assert options.override_for("S2") is None
    assert CameraOptions.from_options({"mode": "auto_pca"}, "camera").overrides == {}


def test_session_camera_uses_the_override_and_skips_the_contacts(monkeypatch):
    from pathlib import Path

    from postprocessing.contact_interpolation.review_camera import CameraOptions

    review = _load_script(monkeypatch, "_ci_review_camera", "contact_interpolation_review.py")
    options = CameraOptions.from_options(
        {"mode": "auto_pca", "overrides": {"S1": {"elev_deg": 22.0, "azim_deg": -58.0}}}, "camera")
    inputs = review.SessionInputs("S1", Path("unused.ply"),
                                  [review.BlockInputs("block-order-01", Path("missing.csv"),
                                                      Path("missing.parquet"), Path("x.mp4"))],
                                  Path("out"))
    # The override needs no contact: the missing block CSV is never read.
    camera = review.session_camera(inputs, options, _dome_patch())
    np.testing.assert_allclose(camera.rotation, _old_camera().rotation)


@pytest.mark.parametrize("raw, error, message", [
    ({"mode": "fixed"}, ValueError, "mode must be one of"),
    ({"mode": "auto_pca", "zoom": 2}, KeyError, "unknown key"),
    ({"overrides": {}}, KeyError, "mode is required"),
    ({"mode": "auto_pca", "overrides": {"S1": {"elev_deg": 1.0}}}, KeyError, "exactly"),
    ({"mode": "auto_pca", "overrides": {"S1": {"elev_deg": 1.0, "azim_deg": 2.0, "roll_deg": 0}}},
     KeyError, "exactly"),
    ({"mode": "auto_pca", "overrides": {"S1": {"elev_deg": "high", "azim_deg": 2.0}}},
     ValueError, "finite number"),
    ({"mode": "auto_pca", "overrides": None}, TypeError, "must be a mapping"),
    ("auto_pca", TypeError, "must be a mapping"),
])
def test_camera_options_reject_a_bad_mode_or_key(raw, error, message):
    from postprocessing.contact_interpolation.review_camera import CameraOptions

    with pytest.raises(error, match=message):
        CameraOptions.from_options(raw, "camera")


def test_shipped_review_yaml_camera_is_auto_pca():
    from pathlib import Path

    from ruamel.yaml import YAML

    from postprocessing.contact_interpolation.review_camera import CameraOptions

    path = (Path(__file__).resolve().parents[2] / "configs"
            / "contact_interpolation_review_dag.yaml")
    config = YAML(typ="rt").load(path.read_text(encoding="utf-8"))
    options = config["tasks"]["render_review_videos"]["options"]
    assert "view_elev_deg" not in options and "view_azim_deg" not in options
    camera = CameraOptions.from_options(options["camera"], "camera")
    assert camera.mode == "auto_pca" and camera.overrides == {}


def test_read_contact_positions_deduplicates(tmp_path):
    from postprocessing.contact_interpolation.review_tasks import read_contact_positions

    csv = tmp_path / "block.csv"
    pd.DataFrame({"contact_points": [_cell((1.0, 2.0, 3.0), (4.0, 5.0, 6.0)), None, "[]",
                                     _cell((1.0, 2.0, 3.0))]}).to_csv(csv, index=False)
    np.testing.assert_array_equal(read_contact_positions(csv),
                                  [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])


# ------------------------------------------- filled gaps (contact-features-1khz)

def test_filled_gaps_are_exactly_the_gaps_the_morph_fills():
    """``ContactMorphRun.filled_gaps`` inner rows == the rows flagged interpolated.

    Covers the gap rule (frame skip, an anchor without contact) and the touch
    scope (a touch boundary), before and after the segments are consumed.
    """
    from postprocessing.contact_interpolation import prepare_contact_morph

    vertices = _strip()
    p = [(float(x), 2.0, 0.0) for x in (0, 3, 6, 9, 12, 15, 18)]
    cells = [_cell(p[0]), _cell(p[1]), _cell(p[2]), "[]", _cell(p[3]), _cell(p[4]),
             _cell(p[5]), _cell(p[6])]
    frames = [10, 11, 12, 13, 14, 16, 17, 18]          # skip between 14 and 16
    frame = _block(cells, frames, lead=2, tail=3)
    rows, anchor_frames = anchor_rows_from_frame_index(frame["frame_index"], "synthetic-block")
    touch_ids = np.full(len(frame), np.nan)
    touch_ids[rows] = [1, 1, 2, 2, 2, 2, 2, 2]         # boundary between anchors 1 and 2
    common = {k: v for k, v in PARAMS.items() if k != "touch_scope"}
    options = {**common, "touch_scope": "within_touch",
               "measured_depths": _measured_depths(frame, vertices),
               "times": np.arange(len(frame), dtype=np.float64) / 1000.0,
               "touch_ids": touch_ids}

    run = prepare_contact_morph(frame, rows, anchor_frames, _model(vertices), **options)
    gaps = run.filled_gaps()
    assert gaps.dtype == np.int64 and gaps.shape == (3, 2)
    # Filled: 10-11 (touch 1), 16-17 and 17-18 (touch 2). Not filled: 11-12
    # (touch boundary), 12-13 and 13-14 (anchor 13 has no contact), 14-16 (frame skip).
    np.testing.assert_array_equal(gaps, rows[[[0, 1], [5, 6], [6, 7]]])
    list(run.segments())
    np.testing.assert_array_equal(run.filled_gaps(), gaps)

    result, _ = interpolate_contact_column(
        frame, rows, anchor_frames, _model(vertices),
        **options, depth_output_column="contact_depths_interpolated")
    inner = np.zeros(len(frame), dtype=bool)
    for r0, r1 in gaps:
        inner[r0 + 1:r1] = True
    np.testing.assert_array_equal(result["contact_points_is_interpolated"].to_numpy(), inner)
