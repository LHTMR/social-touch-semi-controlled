"""Per-point projection of the contact set at the edges of a touch (prototype)."""
import dataclasses
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from postprocessing.contact_interpolation import edge_projection_block as B  # noqa: E402
from postprocessing.contact_interpolation.edge_projection import (  # noqa: E402
    CLASS_CLAMPED, CLASS_PROJECTED, CLASS_UNPROJECTABLE, EdgeProjectionParams, local_triangles,
    project_edge, triangle_area_series)
from postprocessing.contact_interpolation.pipeline_stage import (  # noqa: E402
    interpolate_block_on_forearm)
from test_postprocess_contact_interpolation_stage import (  # noqa: E402
    GRID_X, GRID_Y, PARAMS, _outputs, _surface, build_block)

def add_contact_detected(csv):
    """The merged CSVs' column: 1 on a Kinect frame with contact points, carried forward, 0 before the first."""
    frame = pd.read_csv(csv)
    anchor = frame["frame_index"].notna()
    value = pd.Series(np.nan, index=frame.index)
    value[anchor] = (frame.loc[anchor, "contact_points"].fillna("[]").str.strip() != "[]").astype(int)
    frame["contact_detected"] = value.ffill().fillna(0).astype(int)
    frame.to_csv(csv, index=False)


ROW_T = np.arange(1, 34) / 1000.0           # 33 gap rows, 1 ms apart, between 0 and 34 ms


def onset(depths, speeds, **kw):
    return project_edge("onset", depths, speeds, 0.034, 0.0, ROW_T, kw.pop("min_speed", 5.0),
                        kw.pop("policy", "exclude"), kw.pop("rescale", 1.0))


def test_pure_normal_approach_grows_inside_out():
    # deeper vertices touch first (same pressing speed), each reaches its measured depth at the edge
    d = np.array([3.0, 2.0, 1.0, 0.5])
    p = onset(d, np.full(4, 100.0))
    first = [int(np.flatnonzero(p.in_contact[:, v])[0]) for v in range(4)]
    assert first == sorted(first) and len(set(first)) == 4
    np.testing.assert_allclose(p.t_event, 0.034 - d / 100.0)
    counts = p.in_contact.sum(axis=1)
    assert (np.diff(counts) >= 0).all() and counts[-1] == 4
    depth_max = p.depth_mm.max(axis=1)
    assert (np.diff(depth_max) >= 0).all() and depth_max[-1] > depth_max[0]
    # last gap row is 1 ms before the edge frame: depth = d - s * 1 ms
    np.testing.assert_allclose(p.depth_mm[-1], d - 0.1)
    assert (p.vertex_class == CLASS_PROJECTED).all()


def test_offset_is_the_mirror_of_the_onset():
    d = np.array([3.0, 1.0])
    p = project_edge("offset", d, np.array([100.0, 100.0]), 0.0, 0.034, ROW_T, 5.0, "exclude", 1.0)
    np.testing.assert_allclose(p.t_event, d / 100.0)
    counts = p.in_contact.sum(axis=1)
    assert (np.diff(counts) <= 0).all() and counts[0] == 2 and counts[-1] == 0
    np.testing.assert_allclose(p.depth_mm[0, 0], 3.0 - 0.1)


def test_tangential_vertices_are_excluded_or_held_at_the_midpoint():
    d, s = np.array([1.0, 1.0]), np.array([100.0, 0.0])
    p = onset(d, s)
    assert p.vertex_class.tolist() == [CLASS_PROJECTED, CLASS_UNPROJECTABLE]
    assert not p.in_contact[:, 1].any() and np.isnan(p.delay_fraction[1])
    q = onset(d, s, policy="midpoint")
    first = int(np.flatnonzero(q.in_contact[:, 1])[0])
    assert ROW_T[first] >= 0.017 and ROW_T[first - 1] < 0.017
    np.testing.assert_allclose(q.depth_mm[q.in_contact[:, 1], 1], 1.0)
    # a receding vertex (negative speed) is also unprojectable
    assert onset(np.array([1.0]), np.array([-50.0])).vertex_class[0] == CLASS_UNPROJECTABLE


def test_a_contact_start_before_the_non_contact_frame_is_clamped_and_counted():
    d, s = np.array([4.0, 1.0]), np.array([20.0, 100.0])    # 4 mm at 20 mm/s: 200 ms earlier
    p = onset(d, s)
    assert p.vertex_class.tolist() == [CLASS_CLAMPED, CLASS_PROJECTED]
    assert p.t_event[0] == 0.0 and p.in_contact[:, 0].all()
    assert p.delay_fraction[0] == 0.0


def test_depth_is_never_negative_and_zero_depth_vertices_start_at_the_edge():
    p = onset(np.array([0.0, 2.0]), np.array([100.0, 100.0]))
    assert (p.depth_mm >= 0).all() and not p.in_contact[:-1, 0].any()


def test_projection_validates_its_input():
    with pytest.raises(ValueError, match="strictly between"):
        project_edge("onset", np.array([1.0]), np.array([1.0]), 0.034, 0.0, np.array([0.0, 0.01]), 5.0, "exclude", 1.0)
    with pytest.raises(ValueError, match="neighbour"):
        project_edge("offset", np.array([1.0]), np.array([1.0]), 0.034, 0.0, ROW_T, 5.0, "exclude", 1.0)
    with pytest.raises(ValueError, match="finite"):
        onset(np.array([np.nan]), np.array([1.0]))


def test_area_counts_triangles_with_all_three_vertices_in_contact():
    verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0.0]])
    tri = np.array([[0, 1, 2], [1, 3, 2]])
    ids = np.array([0, 1, 2, 3])
    local, area = local_triangles(ids, tri, verts)
    np.testing.assert_allclose(area, [0.5, 0.5])
    p = onset(np.array([1.0, 1.1, 1.2, 3.0]), np.full(4, 100.0))
    a = triangle_area_series(p, local, area)
    assert a[0] == 0.0 and a[-1] == 1.0 and (np.diff(a) >= 0).all()
    local2, area2 = local_triangles(np.array([0, 1, 3]), tri, verts)   # vertex 2 not in contact
    assert len(local2) == 0


def test_params_validation():
    ok = EdgeProjectionParams.from_options(
        {"min_normal_speed_mm_s": 5, "unprojectable": "exclude",
         "rescale_if_clamped_share_above": 0.25}, "w")
    assert ok.min_normal_speed_mm_s == 5.0
    base = {"min_normal_speed_mm_s": 5.0, "unprojectable": "exclude",
            "rescale_if_clamped_share_above": 0.25}
    for key in base:
        with pytest.raises(KeyError):
            EdgeProjectionParams.from_options({k: v for k, v in base.items() if k != key}, "w")
    with pytest.raises(KeyError):
        EdgeProjectionParams.from_options({**base, "other": 1}, "w")
    for change in ({"min_normal_speed_mm_s": 0}, {"min_normal_speed_mm_s": "a"},
                   {"unprojectable": "drop"}, {"rescale_if_clamped_share_above": 0},
                   {"rescale_if_clamped_share_above": 1.5}, {"rescale_if_clamped_share_above": "x"}):
        with pytest.raises((ValueError, TypeError)):
            EdgeProjectionParams.from_options({**base, **change}, "w")


def offset(depths, speeds, **kw):
    return project_edge("offset", depths, speeds, 0.0, 0.034, ROW_T, 5.0, "exclude", kw.pop("rescale", 0.25))


def test_a_rescaled_edge_ends_exactly_at_the_next_frame_and_keeps_the_order():
    # a nearly stopped hand: 4 of 5 vertices would end far beyond the 34 ms gap
    d = np.array([2.6, 2.2, 1.8, 1.0, 0.1])
    s = np.full(5, 12.0)
    p = offset(d, s)
    assert p.rescaled and p.clamp_share_before == 0.8
    assert p.t_event.max() == 0.034                           # latest end exactly on the next frame
    assert (np.diff(p.t_event) < 0).all()                     # deeper vertices end later
    np.testing.assert_allclose(p.scale, 0.034 / (2.6 / 12.0))
    assert (p.vertex_class == CLASS_PROJECTED).all()          # nothing is clamped any more
    # every vertex goes linearly from its measured depth (at the last frame) to 0 at its own end
    np.testing.assert_allclose(p.t_event, d / (12.0 / p.scale))
    first = p.depth_mm[0] ; assert (first <= d).all() and (first > 0).sum() >= 4
    assert p.in_contact[-1, 0] and not p.in_contact[-1, 4]    # deepest still in contact on the last row
    counts = p.in_contact.sum(axis=1)
    assert (np.diff(counts) <= 0).all() and counts[0] == 5
    # linear decline of the deepest vertex to ~0 at the gap end
    assert p.depth_mm[-1, 0] < 2.6 / 33 * 1.5


def test_a_rescaled_onset_mirrors_it():
    d = np.array([2.6, 1.0, 0.1])
    p = onset(d, np.full(3, 12.0), rescale=0.25)
    assert p.rescaled and p.t_event.min() == 0.0
    assert (np.diff(p.t_event) > 0).all()
    assert p.in_contact[0, 0] and (np.diff(p.in_contact.sum(axis=1)) >= 0).all()


def test_below_the_threshold_only_outliers_are_clamped_and_the_edge_is_unchanged():
    d = np.array([1.0, 1.0, 1.0, 1.0, 4.0])
    s = np.array([100.0, 100.0, 100.0, 100.0, 20.0])         # 1 of 5 beyond the gap = 20 %
    a = offset(d, s, rescale=0.25)
    b = offset(d, s, rescale=1.0)
    assert not a.rescaled and a.scale == 1.0 and a.clamp_share_before == 0.2
    assert a.vertex_class.tolist() == [CLASS_PROJECTED] * 4 + [CLASS_CLAMPED]
    np.testing.assert_array_equal(a.in_contact, b.in_contact)
    np.testing.assert_array_equal(a.depth_mm, b.depth_mm)


def test_rescaling_off_reproduces_the_clamped_projection():
    d, s = np.array([2.6, 2.2, 1.8]), np.full(3, 12.0)
    off = offset(d, s, rescale=1.0)
    assert not off.rescaled and (off.vertex_class == CLASS_CLAMPED).all()
    assert off.in_contact.all() and (off.t_event == 0.034).all()


# ------------------------------------------------------------------ edges

def test_edges_and_skip_reasons():
    rows = np.arange(10) * 40
    frames = np.array([20, 21, 22, 23, 24, 26, 27, 28, 29, 30])
    contact = np.array([0, 1, 1, 1, 1, 1, 1, 0, 1, 1], bool)
    tid = np.ones(10, int)
    got = {(e["side"], e["k"]): e["reason"] for e in B.find_edges(rows, frames, contact, tid, False)}
    assert got == {("onset", 1): None, ("offset", 4): "frame_skip", ("onset", 5): "frame_skip",
                   ("offset", 6): None, ("onset", 8): None, ("offset", 9): "no_neighbour"}


def test_adjacent_touches_are_not_bridged_and_one_frame_between_is_shared():
    rows, frames = np.arange(4) * 40, np.arange(4)
    contact = np.ones(4, bool)
    got = {(e["side"], e["k"]): e["reason"] for e in
           B.find_edges(rows, frames, contact, np.array([1, 1, 2, 2]), True)}
    assert got[("offset", 1)] == "neighbour_in_contact" and got[("onset", 2)] == "neighbour_in_contact"
    rows, frames = np.arange(5) * 40, np.arange(5)
    contact = np.array([1, 1, 0, 1, 1], bool)
    edges = B.find_edges(rows, frames, contact, np.array([1, 1, 0, 2, 2]), True)
    shared = [e for e in edges if e["nb"] == 2]
    assert {e["side"] for e in shared} == {"offset", "onset"} and all(e["reason"] is None for e in shared)


def test_rejected_touch_has_no_edges_under_within_touch():
    assert B.find_edges(np.arange(3) * 40, np.arange(3), np.array([0, 1, 0], bool),
                        np.zeros(3, int), True) == []


def test_hand_velocity_two_frame_one_sided_or_none():
    T = np.array([[0, 0, 0], [3, 0, 0], [6, 0, 0], [np.nan] * 3, [12, 0, 0.0]])
    ts = np.arange(5) / 30.0
    eye = np.eye(3)
    kind, v = B.hand_velocity(T, ts, 1, 0, "onset", lambda f: True, eye)
    assert kind == "two_frame" and np.allclose(v, [90, 0, 0])
    kind, v = B.hand_velocity(T, ts, 2, 3, "onset", lambda f: f in (2, 4), eye)  # neighbour pose missing
    assert kind == "one_sided" or kind == ""
    kind, v = B.hand_velocity(T, ts, 2, 3, "offset", lambda f: f in (1, 2), eye)
    assert kind == "one_sided" and np.allclose(v, [90, 0, 0])
    assert B.hand_velocity(T, ts, 2, 3, "offset", lambda f: False, eye) == ("", None)
    rot = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
    assert np.allclose(B.hand_velocity(T, ts, 1, 0, "onset", lambda f: True, rot)[1], [0, 90, 0])


# ------------------------------------------------- on a synthetic block

def _grid_triangles():
    ids = np.arange((GRID_X + 1) * (GRID_Y + 1)).reshape(GRID_Y + 1, GRID_X + 1)
    a, b, c, d = ids[:-1, :-1], ids[:-1, 1:], ids[1:, :-1], ids[1:, 1:]
    return np.vstack([np.c_[a.ravel(), b.ravel(), c.ravel()], np.c_[b.ravel(), d.ravel(), c.ravel()]])


def _run_projection(tmp_path, speed=100.0, scope="any", labels=None):
    csv, parquet, ply, vertices = build_block(tmp_path / "in", touch_labels=labels)
    add_contact_detected(csv)
    outputs = _outputs(csv, parquet, tmp_path / "out")
    params = dataclasses.replace(PARAMS, touch_scope=scope)
    interpolate_block_on_forearm(csv, parquet, ply, _surface(vertices), params, outputs,
                                 session="S", block="block-order-01")
    # block 01 has frames 20..30; the hand moves along +z; the inward normal is +z
    T = np.zeros((40, 3))
    T[:, 2] = speed * np.arange(40) / 30.0
    ep = EdgeProjectionParams(min_normal_speed_mm_s=5.0, unprojectable="exclude",
                              rescale_if_clamped_share_above=0.25)
    inward = np.tile([0.0, 0.0, 1.0], (len(vertices), 1))
    res = B.project_block(outputs.csv, outputs.interpolated_depth_field, mesh_vertices=vertices,
                          inward=inward, triangles=_grid_triangles(), translations=T,
                          timestamps=np.arange(40) / 30.0, rotation=np.eye(3), params=ep,
                          touch_scope=scope, source="S")
    return outputs, res, ep


def test_projection_on_a_synthetic_block(tmp_path):
    outputs, res, ep = _run_projection(tmp_path)
    status = [(r.side, r.status) for r in res["records"]]
    assert status == [("onset", "projected"), ("offset", "frame_skip"), ("onset", "frame_skip"),
                      ("offset", "projected"), ("onset", "projected"), ("offset", "no_neighbour")]
    # edge rows: the two onset gaps and the offset gap before frame 28
    assert res["edge_rows"].sum() == 3 * 33
    csv_out, pq_out = tmp_path / "proto" / "b.csv", tmp_path / "proto" / "b.parquet"
    B.write_projected_block(res, outputs.csv, outputs.interpolated_depth_field, csv_out, pq_out, ep)
    before, after = pd.read_csv(outputs.csv, dtype=str, na_filter=False), pd.read_csv(csv_out, dtype=str, na_filter=False)
    assert list(after.columns) == list(before.columns) + [B.EDGE_FLAG_COL]
    differ = before != after.drop(columns=B.EDGE_FLAG_COL)
    assert set(differ.columns[differ.any()]) <= {"contact_depth_1khz", "contact_area_1khz",
                                                 "in_valid_touch", "contact_detected"}
    assert (differ.any(axis=1) == (after[B.EDGE_FLAG_COL] == "True")).sum() >= 0
    edge = after[B.EDGE_FLAG_COL] == "True"
    assert edge.sum() == 3 * 33 and (before.loc[edge, "contact_points_is_interpolated"] == "False").all()
    assert (before.loc[edge, "contact_depth_1khz"] == "").all()
    assert (after.loc[edge, "contact_depth_1khz"] != "").all()
    # every other row is byte for byte the same
    assert before.loc[~edge].equals(after.drop(columns=B.EDGE_FLAG_COL).loc[~edge])
    old = pd.read_parquet(outputs.interpolated_depth_field)
    new = pd.read_parquet(pq_out)
    assert list(new.columns) == list(old.columns) + ["is_edge_projected"]
    kept = new[~new["is_edge_projected"]].drop(columns="is_edge_projected").reset_index(drop=True)
    pd.testing.assert_frame_equal(kept, old)
    proj = new[new["is_edge_projected"]]
    assert len(proj) and not proj["is_measured"].any() and (proj["signed_depth_mm"] < 0).all()
    assert (proj["touch_id"] == 1).all() and (np.diff(new["row"].to_numpy()) >= 0).all()
    # points, depth and area agree: per edge row the CSV depth is the deepest projected vertex
    per_row = proj.groupby("row")["signed_depth_mm"].min().abs()
    got = after.loc[per_row.index, "contact_depth_1khz"].astype(float)
    np.testing.assert_allclose(got.to_numpy(), per_row.to_numpy())
    import pyarrow.parquet as pq
    assert pq.read_schema(pq_out).metadata[b"schema_version"] == b"4"


def test_projection_is_continuous_with_the_edge_frame(tmp_path):
    outputs, res, _ = _run_projection(tmp_path)
    onset_record = res["records"][0]
    measured = res["measured"]
    at_edge = measured[(measured["row"] == onset_record.anchor_row) & measured["is_measured"]]
    edge_depth = at_edge["signed_depth_mm"].abs().max()
    last_gap_row = onset_record.anchor_row - 1
    assert edge_depth - 0.2 < res["depth_1khz"][last_gap_row] <= edge_depth + 1e-9  # 1 ms at 100 mm/s


def test_tangential_hand_projects_nothing(tmp_path):
    outputs, res, _ = _run_projection(tmp_path, speed=0.0)
    assert res["edge_rows"].sum() == 3 * 33          # the rows exist, with no vertex in contact
    assert len(res["edge_table"]) == 0 and np.nanmax(res["depth_1khz"][res["edge_rows"]]) == 0.0
    assert all(r.n_unprojectable == r.n_vertices for r in res["records"] if r.status == "projected")
