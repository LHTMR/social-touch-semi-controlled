"""Contact group IDs: known answers, the file format, the task and its DAG entry."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from ruamel.yaml import YAML

from postprocessing.contact_interpolation import surface_morph
from preprocessing.contact_groups import labelling
from preprocessing.contact_groups.contact_group_ids_io import (
    build_metadata,
    read_contact_group_ids,
    write_contact_group_ids,
)
from preprocessing.contact_groups.labelling import label_frames

ROOT = Path(__file__).resolve().parents[2]
TASK_FILE = ROOT / "code/scripts/_3_preprocessing/_4_somatosensory_quantification/label_contact_groups.py"
WORKFLOW_DAG = "preprocess_workflow_kinect_auto_dag.yaml"
EPS, MIN_SIZE = 4.0, 3

PATCH_A = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]
PATCH_B = [[30.0, 0.0, 0.0], [31.0, 0.0, 0.0], [32.0, 0.0, 0.0]]
SPECK = [[100.0, 0.0, 0.0], [101.0, 0.0, 0.0]]


def _cell(points) -> str:
    return "[" + " ".join(f"[{x} {y} {z}]" for x, y, z in points) + "]"


def _labels(points) -> list:
    table = label_frames([0], [_cell(points)], cluster_eps_mm=EPS, min_cluster_size=MIN_SIZE)
    return table["contact_group_id"].tolist()


def _metadata(**overrides) -> dict:
    values = dict(source_csv="a.csv", source_sha256="0" * 64, cluster_eps_mm=EPS,
                  min_cluster_size=MIN_SIZE, code_commit="1" * 40)
    values.update(overrides)
    return build_metadata(**values)


def _table(frames=(5, 5, 5, 9), points=(0, 1, 2, 0), groups=(0, 0, 1, 0)) -> pd.DataFrame:
    return pd.DataFrame({
        "frame_index": np.array(frames, dtype=np.int32),
        "point_index": np.array(points, dtype=np.int32),
        "contact_group_id": np.array(groups, dtype=np.int32),
    })


def _load_task():
    spec = importlib.util.spec_from_file_location("label_contact_groups_task", TASK_FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _dag_tasks(dag_name: str):
    with open(ROOT / "configs" / dag_name, encoding="utf-8") as stream:
        return YAML(typ="rt").load(stream)["tasks"]


class TestKnownAnswers:
    @pytest.mark.parametrize("points, expected", [
        (PATCH_A + SPECK + PATCH_B, [0, 0, 0, 1, 1, 1, 1, 1]),
        (PATCH_B + SPECK + PATCH_A, [0, 0, 0, 0, 0, 1, 1, 1]),
        (SPECK + PATCH_A + PATCH_B, [1, 1, 0, 0, 0, 1, 1, 1]),
    ])
    def test_numbering_follows_cell_order(self, points, expected):
        assert _labels(points) == expected

    def test_all_specks_are_one_group(self):
        assert _labels([[0.0, 0.0, 0.0], [50.0, 0.0, 0.0]]) == [0, 0]

    def test_exactly_eps_apart_join(self):
        assert _labels([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [8.0, 0.0, 0.0]]) == [0, 0, 0]

    def test_just_over_eps_split(self):
        other = [[x + 6.001, 0.0, 0.0] for x in (0.0, 1.0, 2.0)]
        assert _labels(PATCH_A + other) == [0, 0, 0, 1, 1, 1]

    def test_worked_example_of_the_plan(self):
        other = [[12.0, 0.0, 0.0], [13.0, 0.0, 0.0], [14.0, 0.0, 0.0]]
        table = label_frames([7], [_cell(PATCH_A + other)], cluster_eps_mm=EPS, min_cluster_size=MIN_SIZE)
        assert table["frame_index"].tolist() == [7] * 6
        assert table["point_index"].tolist() == [0, 1, 2, 3, 4, 5]
        assert table["contact_group_id"].tolist() == [0, 0, 0, 1, 1, 1]

    def test_empty_cell_gives_no_rows(self):
        table = label_frames([3, 4], ["[]", _cell(PATCH_A)], cluster_eps_mm=EPS, min_cluster_size=MIN_SIZE)
        assert table["frame_index"].tolist() == [4, 4, 4]
        assert label_frames([3], ["[]"], cluster_eps_mm=EPS, min_cluster_size=MIN_SIZE).empty

    def test_permuted_input_gives_the_same_partition(self):
        points = np.array(PATCH_A + SPECK + PATCH_B)
        order = np.random.default_rng(0).permutation(len(points))
        first = np.array(_labels(points.tolist()))
        second = np.array(_labels(points[order].tolist()))
        pairs = set(zip(first[order].tolist(), second.tolist()))
        assert len(pairs) == len(set(first.tolist())) == len(set(second.tolist()))

    @pytest.mark.parametrize("cell", ["not a cell", ""])
    def test_malformed_cell_raises(self, cell):
        with pytest.raises(ValueError):
            label_frames([0], [cell], cluster_eps_mm=EPS, min_cluster_size=MIN_SIZE)

    def test_frames_that_do_not_increase_raise(self):
        with pytest.raises(ValueError, match="strictly increase"):
            label_frames([1, 1], ["[]", "[]"], cluster_eps_mm=EPS, min_cluster_size=MIN_SIZE)

    @pytest.mark.parametrize("eps, size", [(0.0, 3), (-1.0, 3), (4.0, 0)])
    def test_bad_parameters_raise(self, eps, size):
        with pytest.raises(ValueError):
            label_frames([0], ["[]"], cluster_eps_mm=eps, min_cluster_size=size)

    def test_wrong_label_count_raises(self, monkeypatch):
        monkeypatch.setattr(labelling, "cluster_points", lambda points, eps, size: np.zeros(1, dtype=int))
        with pytest.raises(ValueError, match="label"):
            label_frames([0], [_cell(PATCH_A)], cluster_eps_mm=EPS, min_cluster_size=MIN_SIZE)


class TestInStep:
    def test_uses_the_real_cluster_points(self):
        assert labelling.cluster_points is surface_morph.cluster_points

    def test_parameters_equal_the_postprocess_dag(self):
        ours = _dag_tasks(WORKFLOW_DAG)["label_contact_groups"]["options"]
        theirs = _dag_tasks("postprocess_workflow_kinect_auto_dag.yaml")["interpolate_contacts_on_forearm"]["options"]
        assert ours["cluster_eps_mm"] == theirs["cluster_eps_mm"]
        assert ours["min_cluster_size"] == theirs["min_cluster_size"]

    def test_no_stage_depends_on_the_task(self):
        tasks = _dag_tasks(WORKFLOW_DAG)
        assert list(tasks["label_contact_groups"]["depends_on"]) == ["compute_somatosensory_characteristics"]
        for name, task in tasks.items():
            assert "label_contact_groups" not in (task.get("depends_on") or []), name

    def test_output_is_outside_the_stage_outputs_and_unify_inputs(self):
        compute = (TASK_FILE.parent / "compute_somatosensory_characteristics.py").read_text(encoding="utf-8")
        assert "contact_group_ids" not in compute
        workflow = (ROOT / "code/scripts/preprocess_workflow_kinect_auto.py").read_text(encoding="utf-8")
        unify = workflow[workflow.index('{"name": "unify_processed_data"'):]
        assert "contact_group_ids" not in unify


class TestFile:
    def _write_raw(self, path, table, metadata):
        arrow = pa.Table.from_pandas(table, preserve_index=False)
        pq.write_table(arrow.replace_schema_metadata(
            {key.encode(): value.encode() for key, value in metadata.items()}), path)

    def test_round_trip(self, tmp_path):
        path = tmp_path / "x_contact_group_ids.parquet"
        write_contact_group_ids(_table(), _metadata(), path)
        table, metadata = read_contact_group_ids(path)
        pd.testing.assert_frame_equal(table, _table())
        assert metadata == _metadata()

    def test_empty_table_round_trips(self, tmp_path):
        path = tmp_path / "x.parquet"
        write_contact_group_ids(_table((), (), ()), _metadata(), path)
        assert read_contact_group_ids(path)[0].empty

    @pytest.mark.parametrize("table", [
        _table(points=(0, 2, 3, 0)),    # gap in point_index
        _table(points=(0, 0, 1, 0)),    # duplicate point
        _table(points=(1, 2, 3, 0)),    # not from 0
        _table(groups=(0, 0, 2, 0)),    # gap in groups
        _table(groups=(-1, -1, 0, 0)),  # negative
        _table(frames=(9, 9, 9, 5)),    # unsorted
    ])
    def test_writer_refuses_a_bad_table(self, tmp_path, table):
        with pytest.raises(ValueError):
            write_contact_group_ids(table, _metadata(), tmp_path / "x.parquet")
        assert list(tmp_path.iterdir()) == []

    @pytest.mark.parametrize("key, value", [
        ("schema", "other"),
        ("schema_version", "2"),
        ("produced_by", "other"),
        ("source_sha256", "abc"),
        ("code_commit", "e4c2649"),
        ("cluster_eps_mm", "0.0"),
        ("min_cluster_size", "0"),
    ])
    def test_reader_refuses_a_bad_metadata_value(self, tmp_path, key, value):
        path = tmp_path / "x.parquet"
        self._write_raw(path, _table(), {**_metadata(), key: value})
        with pytest.raises(ValueError):
            read_contact_group_ids(path)

    @pytest.mark.parametrize("key", list(_metadata()))
    def test_reader_refuses_a_missing_metadata_key(self, tmp_path, key):
        path = tmp_path / "x.parquet"
        metadata = _metadata()
        del metadata[key]
        self._write_raw(path, _table(), metadata)
        with pytest.raises(ValueError, match="lacks"):
            read_contact_group_ids(path)

    def test_reader_refuses_no_metadata(self, tmp_path):
        path = tmp_path / "x.parquet"
        pq.write_table(pa.Table.from_pandas(_table(), preserve_index=False).replace_schema_metadata(None), path)
        with pytest.raises(ValueError, match="no metadata"):
            read_contact_group_ids(path)

    def test_reader_refuses_an_extra_column(self, tmp_path):
        path = tmp_path / "x.parquet"
        self._write_raw(path, _table().assign(extra=np.int32(1)), _metadata())
        with pytest.raises(ValueError, match="columns"):
            read_contact_group_ids(path)

    def test_reader_refuses_a_wrong_dtype(self, tmp_path):
        path = tmp_path / "x.parquet"
        table = _table()
        table["contact_group_id"] = table["contact_group_id"].astype("int64")
        self._write_raw(path, table, _metadata())
        with pytest.raises(ValueError, match="contact_group_id"):
            read_contact_group_ids(path)

    def test_reader_refuses_a_gap_in_point_index(self, tmp_path):
        path = tmp_path / "x.parquet"
        self._write_raw(path, _table(points=(0, 2, 3, 0)), _metadata())
        with pytest.raises(ValueError, match="point_index"):
            read_contact_group_ids(path)


def _write_block(folder: Path) -> Path:
    csv = folder / "b_contact_and_kinematic_data.csv"
    csv.write_text(
        "frame_index,time,contact_points\n"
        "0,0.0,[]\n"
        f"1,0.1,{_cell(PATCH_A + PATCH_B)}\n"
        f"2,0.2,{_cell(SPECK + PATCH_A)}\n",
        encoding="utf-8",
    )
    return csv


class TestTask:
    def _run(self, task, csv, output):
        return task.label_contact_groups(csv, output, cluster_eps_mm=EPS, min_cluster_size=MIN_SIZE)

    def test_writes_table_and_metadata(self, tmp_path):
        csv = _write_block(tmp_path)
        output = tmp_path / "b_contact_group_ids.parquet"
        assert self._run(_load_task(), csv, output) == output
        table, metadata = read_contact_group_ids(output)
        assert table["frame_index"].tolist() == [1] * 6 + [2] * 5
        assert table["point_index"].tolist() == list(range(6)) + list(range(5))
        assert table["contact_group_id"].tolist() == [0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0]
        assert metadata["source_csv"] == csv.name
        assert metadata["source_sha256"] == hashlib.sha256(csv.read_bytes()).hexdigest()
        assert metadata["cluster_eps_mm"] == "4.0"
        assert metadata["min_cluster_size"] == "3"
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, check=True,
                              capture_output=True, text=True).stdout.strip()
        assert metadata["code_commit"] == head

    def test_existing_files_are_byte_identical(self, tmp_path):
        csv = _write_block(tmp_path)
        (tmp_path / "b_contact_depth_field.parquet").write_bytes(b"other")
        digests = lambda: {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in tmp_path.iterdir()}
        before = digests()
        self._run(_load_task(), csv, tmp_path / "b_contact_group_ids.parquet")
        after = digests()
        assert set(after) - set(before) == {"b_contact_group_ids.parquet"}
        assert all(after[name] == digest for name, digest in before.items())

    def test_up_to_date_skips_and_stale_or_deleted_relabels(self, tmp_path):
        task = _load_task()
        csv = _write_block(tmp_path)
        output = tmp_path / "b_contact_group_ids.parquet"
        self._run(task, csv, output)
        written = output.stat().st_mtime_ns
        self._run(task, csv, output)
        assert output.stat().st_mtime_ns == written

        later = time.time() + 100
        os.utime(csv, (later, later))
        self._run(task, csv, output)
        assert output.stat().st_mtime_ns != written

        output.unlink()
        self._run(task, csv, output)
        assert output.exists()

    def test_missing_column_raises(self, tmp_path):
        csv = tmp_path / "b.csv"
        csv.write_text("frame_index,time\n0,0.0\n", encoding="utf-8")
        with pytest.raises(ValueError):
            self._run(_load_task(), csv, tmp_path / "o.parquet")

    def test_missing_csv_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            self._run(_load_task(), tmp_path / "none.csv", tmp_path / "o.parquet")

    def test_csv_without_frames_raises(self, tmp_path):
        csv = tmp_path / "b.csv"
        csv.write_text("frame_index,contact_points\n", encoding="utf-8")
        with pytest.raises(ValueError, match="no frames"):
            self._run(_load_task(), csv, tmp_path / "o.parquet")


_CHILD = """
import json
import numpy as np
from preprocessing.contact_groups.labelling import label_frames
rng = np.random.default_rng(1)
cells = []
for _ in range(50):
    points = rng.uniform(0, 40, size=(60, 3)).round(1)
    cells.append("[" + " ".join(f"[{x} {y} {z}]" for x, y, z in points) + "]")
table = label_frames(list(range(50)), cells, cluster_eps_mm=4.0, min_cluster_size=3)
print(json.dumps(table["contact_group_id"].tolist()))
"""


def test_separate_processes_with_different_hash_seeds_agree():
    outputs = []
    for seed in ("1", "2"):
        environment = {**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": str(ROOT / "code/src")}
        done = subprocess.run([sys.executable, "-c", _CHILD], env=environment, check=True,
                              capture_output=True, text=True, cwd=ROOT)
        outputs.append(json.loads(done.stdout.splitlines()[-1]))
    assert outputs[0] == outputs[1]
    assert len(set(outputs[0])) > 1
