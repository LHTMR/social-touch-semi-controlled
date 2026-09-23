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


def _model(vertices: np.ndarray, cache: int = 64):
    return build_surface_model(vertices, k=8, max_cached_sources=cache)


def _run(frame: pd.DataFrame, vertices: np.ndarray, **overrides):
    rows, frames = anchor_rows_from_frame_index(frame["frame_index"], "synthetic-block")
    params = {**PARAMS, **overrides}
    return interpolate_contact_column(frame, rows, frames, _model(vertices),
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
                                     no_contact=0, rows_interpolated=ROWS_PER_GAP,
                                     empty_share_single_vertex=0)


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
                                "no_contact": 1, "rows_interpolated": 2 * ROWS_PER_GAP,
                                "empty_share_single_vertex": 0}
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
    from postprocessing.contact_interpolation.review_video import PatchColours

    colours = PatchColours(eps=4.0, min_size=3)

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
        InterpolationParams, interpolate_block_contacts, read_review_columns,
        render_block_video,
    )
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
    table = pa.table({"frame_index": pa.array([0], pa.int64())})
    pq.write_table(
        table.replace_schema_metadata({"reference_ply_vertex_count": str(len(vertices))}), parquet)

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
                                 max_surface_distance_mm=15.0, geodesic_cache_sources=50)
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

    columns = read_review_columns(csv, out_csv)
    touches = touches_from_block(original, np.flatnonzero(anchor_mask.to_numpy()),
                                 session="S", block="block-order-01")
    render = RenderParams(sample_every_n_rows=3, playback_fps=30, view_elev_deg=22.0,
                          view_azim_deg=-58.0, cluster_eps=4.0, min_cluster_size=3)
    requested = []

    def rgb(frame_index):
        requested.append(frame_index)
        return np.full((108, 192, 3), 40 * frame_index % 255, np.uint8)

    video_path = out_dir / "videos" / "block-order-01_review.mp4"
    chapters_path = out_dir / "videos" / "block-order-01_chapters.csv"
    video = render_block_video("S", "block-order-01", columns, touches, vertices, render,
                               video_path, chapters_path, rgb)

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
    vertices = _strip()
    table, rows, frames, times = _depth_block([[(_vid(3, 2), -1.0)], [(_vid(4, 2), -2.0)]],
                                              [0, 1], vertices)
    times[rows[0] + 5] = np.nan
    with pytest.raises(ValueError, match="time column is not finite"):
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
                                "no_contact": 1, "rows_interpolated": 2 * ROWS_PER_GAP,
                                "empty_share_single_vertex": 0}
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
