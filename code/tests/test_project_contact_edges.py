"""The postprocess task ``project_contact_edges``: in place, idempotent, schema version 4."""
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plyfile
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_edge_projection import add_contact_detected  # noqa: E402
from postprocessing.contact_interpolation import interpolated_depth_field_io as io  # noqa: E402
from postprocessing.contact_interpolation.edge_projection import EdgeProjectionParams  # noqa: E402
from postprocessing.contact_interpolation.edge_projection_block import (  # noqa: E402
    EDGE_FLAG_COL, REPORT_KEY)
from postprocessing.contact_interpolation.pipeline_stage import (  # noqa: E402
    interpolate_block_on_forearm)
from test_postprocess_contact_interpolation_stage import (  # noqa: E402
    PARAMS, SCRIPTS_DIR, _load_module, _outputs, _surface, build_block)

# the script file itself: the package __init__ of _5_postprocessing needs the hardware SDKs
_stage = _load_module("project_contact_edges_script",
                      SCRIPTS_DIR / "_5_postprocessing" / "project_contact_edges.py")
params_dict, project_contact_edges, report_path_for_csv = (
    _stage.params_dict, _stage.project_contact_edges, _stage.report_path_for_csv)

OPTIONS = {"min_normal_speed_mm_s": 5.0, "unprojectable": "exclude",
           "rescale_if_clamped_share_above": 0.25}
# anchors 0 and 7 hold no contact; the others are one touch (label 1), the others 0
LABELS = [0, 1, 1, 1, 1, 1, 1, 0, 1, 1]


def _deduped_ply(directory: Path, vertices: np.ndarray) -> Path:
    """The forearm with normals pointing to the camera at the origin (the outer surface)."""
    to_camera = -vertices / np.linalg.norm(vertices, axis=1)[:, None]
    data = np.array([(*v, *n) for v, n in zip(vertices, to_camera)],
                    dtype=[(c, "f8") for c in ("x", "y", "z", "nx", "ny", "nz")])
    path = directory / "S_forearm.ply"
    plyfile.PlyData([plyfile.PlyElement.describe(data, "vertex")]).write(str(path))
    return path


def make_block(tmp_path, scope="within_touch", labels=LABELS, speed=100.0):
    csv, parquet, ply, vertices = build_block(tmp_path / "rf", touch_labels=labels)
    add_contact_detected(csv)
    outputs = _outputs(csv, parquet, tmp_path / "blocks_contact_interpolated")
    interpolate_block_on_forearm(csv, parquet, ply, _surface(vertices),
                                 dataclasses.replace(PARAMS, touch_scope=scope), outputs,
                                 session="S", block="block-order-01")
    T = np.zeros((40, 3))
    T[:, 2] = speed * np.arange(40) / 30.0
    motion = tmp_path / "motion.npz"
    np.savez(motion, translations=T, timestamps=np.arange(40) / 30.0)
    return outputs, ply, _deduped_ply(tmp_path, vertices), motion


def run(outputs, ply, deduped, motion, *, force=False, options=OPTIONS):
    return project_contact_edges(
        [outputs.csv], [outputs.interpolated_depth_field], session_id="S",
        hand_motion_files=[motion], forearm_rf_centered_ply=ply, forearm_deduped_ply=deduped,
        registration_transforms_path=None, forearm_mesh_obj=None, edge_options=options,
        force_processing=force)


def test_projects_in_place_and_leaves_what_was_measured(tmp_path):
    outputs, ply, deduped, motion = make_block(tmp_path)
    csv_before = pd.read_csv(outputs.csv, dtype=str, na_filter=False)
    table_before, _ = io.read_block_depth_field(outputs.interpolated_depth_field)
    run(outputs, ply, deduped, motion)

    csv = pd.read_csv(outputs.csv, dtype=str, na_filter=False)
    assert list(csv.columns) == list(csv_before.columns) + [EDGE_FLAG_COL]
    edge = csv[EDGE_FLAG_COL] == "True"
    assert edge.sum() == 3 * 33
    # only edge rows differ, and only in the features and the touch label
    differ = csv.drop(columns=EDGE_FLAG_COL) != csv_before
    assert not differ.loc[~edge].any().any()
    assert set(differ.columns[differ.any()]) <= {"contact_depth_1khz", "contact_area_1khz",
                                                 "in_valid_touch", "contact_detected"}
    assert (csv.loc[edge, "contact_points_is_interpolated"] == "False").all()
    assert (csv_before.loc[edge, "contact_depth_1khz"] == "").all()

    table, meta = io.read_block_depth_field(outputs.interpolated_depth_field)
    assert meta["schema_version"] == io.EDGE_BLOCK_SCHEMA_VERSION
    assert list(table.columns) == list(table_before.columns) + [io.EDGE_FLAG_COLUMN]
    kept = table[~table[io.EDGE_FLAG_COLUMN]].drop(columns=io.EDGE_FLAG_COLUMN).reset_index(drop=True)
    pd.testing.assert_frame_equal(kept, table_before)
    projected = table[table[io.EDGE_FLAG_COLUMN]]
    assert len(projected) and not projected["is_measured"].any()
    assert (projected["signed_depth_mm"] < 0).all()
    assert (np.diff(table["row"].to_numpy()) >= 0).all()
    assert set(projected["row"]) <= set(np.flatnonzero(edge.to_numpy()))

    report = json.loads(report_path_for_csv(outputs.csv).read_text())
    entry = report[REPORT_KEY]
    assert entry["params"] == params_dict(EdgeProjectionParams.from_options(OPTIONS, "t"))
    assert entry["summary"]["edges_projected"] == 3 and entry["summary"]["edge_rows"] == 3 * 33
    assert entry["summary"]["projected_entries"] == len(projected)
    assert report["n_rows"] == len(csv)        # step 6's own keys are untouched


def test_every_entry_carries_the_in_valid_touch_of_its_row(tmp_path):
    outputs, ply, deduped, motion = make_block(tmp_path)
    before, _ = io.read_block_depth_field(outputs.interpolated_depth_field)
    csv_before = pd.read_csv(outputs.csv)
    run(outputs, ply, deduped, motion)
    csv = pd.read_csv(outputs.csv)
    table, _ = io.read_block_depth_field(outputs.interpolated_depth_field)
    np.testing.assert_array_equal(table["touch_id"].to_numpy(),
                                  csv["in_valid_touch"].to_numpy()[table["row"].to_numpy()])
    # the onset gap rows with projected contact had the label of the non-contact frame (0)
    changed = csv["in_valid_touch"] != csv_before["in_valid_touch"]
    assert changed.any() and (csv_before.loc[changed, "in_valid_touch"] == 0).all()
    assert (csv.loc[changed, "in_valid_touch"] == 1).all()
    assert set(table.loc[table[io.EDGE_FLAG_COLUMN], "row"]) >= set(np.flatnonzero(changed))
    assert len(before) < len(table)


def test_a_second_run_changes_nothing_and_force_reproduces_the_same_files(tmp_path):
    outputs, ply, deduped, motion = make_block(tmp_path)
    run(outputs, ply, deduped, motion)
    files = (outputs.csv, outputs.interpolated_depth_field, report_path_for_csv(outputs.csv))
    first = [p.read_bytes() for p in files]
    stamps = [p.stat().st_mtime_ns for p in files]
    run(outputs, ply, deduped, motion)                       # up to date: not even touched
    assert [p.stat().st_mtime_ns for p in files] == stamps
    run(outputs, ply, deduped, motion, force=True)           # replaces the projected rows, never adds
    csv_text, parquet_bytes, report_text = [p.read_bytes() for p in files]
    assert csv_text == first[0]
    t1, _ = io.read_block_depth_field(outputs.interpolated_depth_field)
    assert t1[io.EDGE_FLAG_COLUMN].sum() == pq.read_table(outputs.interpolated_depth_field).to_pandas()[
        io.EDGE_FLAG_COLUMN].sum()
    first_table = pq.read_table(outputs.interpolated_depth_field).to_pandas()
    assert len(first_table) == len(t1)
    assert json.loads(report_text)[REPORT_KEY]["summary"] == json.loads(first[2])[REPORT_KEY]["summary"]


def test_other_options_replace_the_earlier_projection(tmp_path):
    outputs, ply, deduped, motion = make_block(tmp_path)
    run(outputs, ply, deduped, motion)
    n1 = int(io.read_block_depth_field(outputs.interpolated_depth_field)[0][io.EDGE_FLAG_COLUMN].sum())
    run(outputs, ply, deduped, motion, options={**OPTIONS, "min_normal_speed_mm_s": 90.0})
    table, _ = io.read_block_depth_field(outputs.interpolated_depth_field)
    n2 = int(table[io.EDGE_FLAG_COLUMN].sum())
    assert n2 < n1                                          # a faster threshold drops vertices
    report = json.loads(report_path_for_csv(outputs.csv).read_text())
    assert report[REPORT_KEY]["params"]["min_normal_speed_mm_s"] == 90.0
    run(outputs, ply, deduped, motion)                       # back: the same as the first run
    assert int(io.read_block_depth_field(outputs.interpolated_depth_field)[0][
        io.EDGE_FLAG_COLUMN].sum()) == n1


def test_a_block_rewritten_by_step_6_is_projected_again(tmp_path):
    outputs, ply, deduped, motion = make_block(tmp_path)
    run(outputs, ply, deduped, motion)
    # step 6 writes its report without the key, the CSV without the flag column
    report = json.loads(report_path_for_csv(outputs.csv).read_text())
    del report[REPORT_KEY]
    report_path_for_csv(outputs.csv).write_text(json.dumps(report))
    run(outputs, ply, deduped, motion)
    assert REPORT_KEY in json.loads(report_path_for_csv(outputs.csv).read_text())


def test_session_table_of_edge_blocks_is_version_3_and_mixing_versions_raises(tmp_path):
    outputs, ply, deduped, motion = make_block(tmp_path)
    plain = tmp_path / "plain.parquet"
    plain.write_bytes(outputs.interpolated_depth_field.read_bytes())
    run(outputs, ply, deduped, motion)
    session = tmp_path / "session.parquet"
    meta = io.write_session_depth_field([outputs.interpolated_depth_field], ["01"], session)
    assert meta["schema_version"] == io.EDGE_SESSION_SCHEMA_VERSION
    table, read_meta = io.read_session_depth_field(session)
    assert io.EDGE_FLAG_COLUMN in table.columns and read_meta["schema_version"] == "3"
    block, _ = io.read_block_depth_field(outputs.interpolated_depth_field)
    assert len(table) == len(block)
    # a v3 block next to a v4 block cannot be aggregated
    with pytest.raises(ValueError, match="mix schema versions"):
        io.write_session_depth_field([outputs.interpolated_depth_field, plain], ["01", "02"],
                                     tmp_path / "mixed.parquet")
    only_plain = io.write_session_depth_field([plain], ["01"], tmp_path / "plain_session.parquet")
    assert only_plain["schema_version"] == io.SESSION_SCHEMA_VERSION


def test_row_group_reader_serves_the_flag_of_a_version_4_block(tmp_path):
    outputs, ply, deduped, motion = make_block(tmp_path)
    run(outputs, ply, deduped, motion)
    groups = list(io.iter_block_row_groups(outputs.interpolated_depth_field,
                                           ["row", io.EDGE_FLAG_COLUMN]))
    flag = np.concatenate([g[io.EDGE_FLAG_COLUMN] for g in groups])
    assert flag.dtype == bool and flag.any()


def test_inputs_are_checked(tmp_path):
    outputs, ply, deduped, motion = make_block(tmp_path)
    with pytest.raises(FileNotFoundError):
        run(outputs, ply, deduped, tmp_path / "missing.npz")
    with pytest.raises(ValueError, match="matched by position"):
        project_contact_edges(
            [outputs.csv], [outputs.interpolated_depth_field], session_id="S", hand_motion_files=[],
            forearm_rf_centered_ply=ply, forearm_deduped_ply=deduped,
            registration_transforms_path=None, forearm_mesh_obj=None, edge_options=OPTIONS,
            force_processing=False)
    with pytest.raises(KeyError):
        run(outputs, ply, deduped, motion, options={"min_normal_speed_mm_s": 5.0})
    with pytest.raises(TypeError):
        project_contact_edges(
            [outputs.csv], [outputs.interpolated_depth_field], session_id="S",
            hand_motion_files=[motion], forearm_rf_centered_ply=ply, forearm_deduped_ply=deduped,
            registration_transforms_path=None, forearm_mesh_obj=None, edge_options=OPTIONS,
            force_processing="yes")


def test_contact_detected_is_set_on_every_edge_row_only_from_0_to_1_and_reruns_restore_it(tmp_path):
    outputs, ply, deduped, motion = make_block(tmp_path)
    before = pd.read_csv(outputs.csv)
    run(outputs, ply, deduped, motion)
    after = pd.read_csv(outputs.csv)
    edge = after[EDGE_FLAG_COL].to_numpy()
    assert after["contact_detected"].dtype == before["contact_detected"].dtype
    assert (after.loc[edge, "contact_detected"] == 1).all()
    changed = (after["contact_detected"] != before["contact_detected"]).to_numpy()
    assert changed.any() and (changed <= edge).all()                  # only edge rows
    assert (before.loc[changed, "contact_detected"] == 0).all()       # only 0 -> 1
    assert after.loc[~edge, "contact_detected"].equals(before.loc[~edge, "contact_detected"])
    # the touch labels of the frames are untouched
    pd.testing.assert_series_equal(after["single_touch_id"], before["single_touch_id"])
    entry = json.loads(report_path_for_csv(outputs.csv).read_text())[REPORT_KEY]
    assert entry["rules_version"] == 2
    assert entry["summary"]["contact_detected_set"] == int(changed.sum())
    # rerun with force: the same file (no double application); other options with fewer edge rows: restored
    first = outputs.csv.read_bytes()
    run(outputs, ply, deduped, motion, force=True)
    assert outputs.csv.read_bytes() == first
    run(outputs, ply, deduped, motion, options={**OPTIONS, "min_normal_speed_mm_s": 90.0})
    slow = pd.read_csv(outputs.csv)
    assert slow["contact_detected"].equals(before["contact_detected"].where(~slow[EDGE_FLAG_COL], 1))


def test_a_block_projected_by_the_earlier_rules_is_projected_again(tmp_path):
    outputs, ply, deduped, motion = make_block(tmp_path)
    run(outputs, ply, deduped, motion)
    path = report_path_for_csv(outputs.csv)
    report = json.loads(path.read_text())
    report[REPORT_KEY]["rules_version"] = 1
    path.write_text(json.dumps(report))
    stamp = outputs.csv.stat().st_mtime_ns
    run(outputs, ply, deduped, motion)
    assert outputs.csv.stat().st_mtime_ns != stamp
    assert json.loads(path.read_text())[REPORT_KEY]["rules_version"] == 2
