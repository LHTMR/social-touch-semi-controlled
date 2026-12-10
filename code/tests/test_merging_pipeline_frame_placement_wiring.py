"""Wiring tests for the frame placement DAG in merging_pipeline_neuron_to_kinect_auto.

The entry script imports the real ``utils`` / ``primary_processing`` packages,
which ``conftest.py`` stubs, so the checks run in a clean child interpreter
(as in test_parallel_execution_removed.py). Nothing is executed for real: the
task flows are replaced by recorders and every path is under ``tmp_path``.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "code" / "scripts"
SRC_DIR = REPO_ROOT / "code" / "src"
CONFIGS_DIR = REPO_ROOT / "configs"

_PROBE = r'''
import json, sys
from pathlib import Path
from types import SimpleNamespace

import merging_pipeline_neuron_to_kinect_auto as m
from utils import DagConfigHandler

data = Path(sys.argv[1])
configs = Path(sys.argv[2])
session, block = "2022-06-17_ST16-05", "block-order-02"
label = f"{session}_semicontrolled_{block}"
video_dir = data / "2_processed" / "kinect" / session / "block-order-02"
nerve_dir = data / "2_processed" / "nerve" / "3_adjusted" / session
config = SimpleNamespace(
    session_id=session, block_id=block,
    source_video=video_dir / f"{session}_semicontrolled_block-order02_kinect.mkv",
    video_processed_output_dir=video_dir,
    nerve_processed_dir=nerve_dir,
    session_merged_output_dir=data / "3_merged" / session,
)
xlsx = data / "quality.xlsx"
for p in (
    video_dir / f"{session}_semicontrolled_block-order02_kinect_unified.csv",
    nerve_dir / f"{label}_nerve.csv",
    data / "2_processed" / "nerve" / "2_block-order" / session / f"{label}_nerve.csv",
    video_dir / "temporal_segmentation" / "LED" / f"{session}_semicontrolled_block-order02_kinect_LED_roi.mp4",
    xlsx,
):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("x")

calls = []
m.unify_dataset = lambda **kw: calls.append(("unify_dataset", str(kw["output_file_path"])))
m.place_frames_on_nerve_ttl_flow = lambda paths, dag, **kw: calls.append(
    ("place_frames_on_nerve_ttl", str(paths["output_path"]), str(paths["frame_placement_sidecar_path"])))
m.filter_by_neural_quality_flow = lambda **kw: calls.append(("filter_by_neural_quality", str(kw["output_csv"])))
m.filter_contact_depth_field_by_neural_quality_flow = lambda **kw: calls.append(
    ("filter_contact_depth_field_by_neural_quality", str(kw["output_path"])))

out = {}
runs = (
    ("main_default", "merging_pipeline_neuron_to_kinect_auto_dag.yaml", None),
    ("main_legacy", "merging_pipeline_neuron_to_kinect_auto_dag.yaml", "legacy"),
    ("main_invalid", "merging_pipeline_neuron_to_kinect_auto_dag.yaml", "bogus"),
    ("dedicated", "merging_pipeline_frame_placement_dag.yaml", None),
)
for key, name, method in runs:
    dag = DagConfigHandler(configs / name)
    dag.parameters["neural_quality_xlsx"] = str(xlsx)
    if method is not None:
        dag.parameters["merge_method"] = method
    calls.clear()
    try:
        result = m.run_single_session_pipeline(config, dag)
    except ValueError as exc:
        out[key] = {"raised": str(exc)}
        continue
    out[key] = {
        "status": result.status, "error": result.error,
        "result_dir": str(result.session_merged_output_dir), "calls": list(calls),
        "root_param": dag.get_parameter("merged_root_dirname"),
        "merge_method_param": dag.get_parameter("merge_method"),
    }
out["default_paths"] = {k: str(v) for k, v in m.resolve_filenames(config).items()}
out["new_paths"] = {k: str(v) for k, v in m.resolve_filenames(config, "3_merged", "3_merged_legacy").items()}
out["legacy_paths"] = {k: str(v) for k, v in m.resolve_filenames(config, "3_merged_legacy").items()}
for key, params in (
    ("guard_equal", {"merge_method": "legacy", "legacy_merged_root_dirname": "3_merged"}),
    ("guard_equal_frame", {"legacy_merged_root_dirname": "3_merged"}),
    ("legacy_key_missing", {"merge_method": "legacy", "legacy_merged_root_dirname": ""}),
    ("schema_key_missing", {"schema_reference_root_dirname": ""}),
):
    dag = DagConfigHandler(configs / "merging_pipeline_neuron_to_kinect_auto_dag.yaml")
    dag.parameters["neural_quality_xlsx"] = str(xlsx)
    dag.parameters.update(params)
    calls.clear()
    try:
        m.run_single_session_pipeline(config, dag)
        out[key] = {"raised": None, "calls": list(calls)}
    except ValueError as exc:
        out[key] = {"raised": str(exc), "calls": list(calls)}
print("<<<JSON>>>" + json.dumps(out) + "<<<END>>>")
'''


@pytest.fixture(scope="module")
def probe(tmp_path_factory) -> dict:
    data = tmp_path_factory.mktemp("data")
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(SRC_DIR), str(SCRIPTS_DIR)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
    )
    env["PYTHONIOENCODING"] = "utf-8"
    done = subprocess.run(
        [sys.executable, "-c", _PROBE, str(data), str(CONFIGS_DIR)],
        check=False, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, encoding="utf-8", timeout=300,
    )
    assert done.returncode == 0, done.stderr[-3000:]
    text = done.stdout
    payload = text[text.index("<<<JSON>>>") + len("<<<JSON>>>"): text.index("<<<END>>>")]
    result = json.loads(payload)
    result["data"] = str(data)
    return result


def _norm(path: str) -> str:
    return path.replace("\\", "/")


def test_main_dag_defaults_to_frame_placement(probe: dict) -> None:
    run = probe["main_default"]
    assert run["status"] == "success", run["error"]
    assert run["merge_method_param"] == "frame_placement"
    assert run["root_param"] == "3_merged"
    assert [c[0] for c in run["calls"]] == [
        "place_frames_on_nerve_ttl", "filter_by_neural_quality", "filter_contact_depth_field_by_neural_quality"]
    assert all("/3_merged/" in _norm(c[1]) for c in run["calls"])
    assert "/frame_placement/" in _norm(run["calls"][0][2])
    assert _norm(run["result_dir"]).endswith("/3_merged/2022-06-17_ST16-05")


def test_main_dag_legacy_switch_writes_into_the_legacy_root(probe: dict) -> None:
    run = probe["main_legacy"]
    assert run["status"] == "success", run["error"]
    assert run["root_param"] == "3_merged"
    assert [c[0] for c in run["calls"]] == [
        "unify_dataset", "filter_by_neural_quality", "filter_contact_depth_field_by_neural_quality"]
    assert all("/3_merged_legacy/" in _norm(c[1]) for c in run["calls"])
    assert _norm(run["result_dir"]).endswith("/3_merged_legacy/2022-06-17_ST16-05")


def test_legacy_paths_never_touch_the_default_root(probe: dict) -> None:
    legacy = {k: _norm(v) for k, v in probe["legacy_paths"].items()}
    for key in ("session_merged_dir", "output_path", "filtered_csv_path", "depth_field_output_path"):
        assert "/3_merged_legacy/2022-06-17_ST16-05" in legacy[key], key
        assert "/3_merged/" not in legacy[key], key


def test_legacy_root_equal_to_merged_root_is_refused(probe: dict) -> None:
    for key in ("guard_equal", "guard_equal_frame"):
        assert "equals merged_root_dirname" in probe[key]["raised"], key
        assert probe[key]["calls"] == [], key


def test_missing_legacy_or_schema_reference_root_is_refused(probe: dict) -> None:
    assert "legacy_merged_root_dirname is required" in probe["legacy_key_missing"]["raised"]
    assert "schema_reference_root_dirname is required" in probe["schema_key_missing"]["raised"]
    assert probe["schema_key_missing"]["calls"] == []


def test_unknown_merge_method_is_refused(probe: dict) -> None:
    assert "merge_method" in probe["main_invalid"]["raised"]


def test_dedicated_dag_and_main_dag_share_frame_placement_parameters() -> None:
    import yaml

    main = yaml.safe_load((CONFIGS_DIR / "merging_pipeline_neuron_to_kinect_auto_dag.yaml").read_text())["parameters"]
    dedicated = yaml.safe_load((CONFIGS_DIR / "merging_pipeline_frame_placement_dag.yaml").read_text())["parameters"]
    own = {"parallel_execution", "kinect_configs", "neural_quality_xlsx", "merge_method",
           "legacy_merged_root_dirname"}
    for key in set(dedicated) - own:
        assert main[key] == dedicated[key], key


def test_default_paths_are_the_configured_session_dir(probe: dict) -> None:
    paths = {k: _norm(v) for k, v in probe["default_paths"].items()}
    session_dir = _norm(probe["default_paths"]["session_merged_dir"])
    assert session_dir.endswith("/3_merged/2022-06-17_ST16-05")
    assert paths["output_path"] == f"{session_dir}/blocks_merged/" + paths["output_path"].rsplit("/", 1)[1]
    assert paths["filtered_csv_path"].startswith(f"{session_dir}/blocks_filtered/")
    assert paths["depth_field_output_path"].startswith(f"{session_dir}/blocks_filtered/")


def test_new_root_moves_every_output_and_keeps_inputs(probe: dict) -> None:
    new = {k: _norm(v) for k, v in probe["new_paths"].items()}
    old = {k: _norm(v) for k, v in probe["default_paths"].items()}
    root = "/3_merged/2022-06-17_ST16-05"
    for key in ("session_merged_dir", "output_path", "filtered_csv_path",
                "depth_field_output_path", "frame_placement_sidecar_path"):
        assert root in new[key], key
    assert new["output_path"].endswith(old["output_path"].rsplit("/", 1)[1])
    assert "/frame_placement/" in new["frame_placement_sidecar_path"]
    # Inputs stay where they are; the schema reference is read from the legacy root.
    for key in ("kinect_path", "nerve_path", "nerve_block_order_path", "roi_clip_path", "depth_field_path"):
        assert new[key] == old[key], key
    
    assert "/3_merged_legacy/2022-06-17_ST16-05/blocks_merged/" in new["schema_reference_path"]
    assert new["schema_reference_path"].endswith("_merged_data.csv")
    assert "/2_block-order/" in new["nerve_block_order_path"]


def test_frame_placement_dag_replaces_unify_dataset(probe: dict) -> None:
    run = probe["dedicated"]
    assert run["status"] == "success", run["error"]
    assert run["root_param"] == "3_merged"
    assert [c[0] for c in run["calls"]] == [
        "place_frames_on_nerve_ttl", "filter_by_neural_quality", "filter_contact_depth_field_by_neural_quality"]
    assert all("/3_merged/" in _norm(c[1]) for c in run["calls"])
    assert "/frame_placement/" in _norm(run["calls"][0][2])
    assert _norm(run["result_dir"]).endswith("/3_merged/2022-06-17_ST16-05")


def test_frame_placement_dag_parameters_load() -> None:
    """Every key the task configuration needs is present in the shipped YAML."""
    import yaml

    parameters = yaml.safe_load((CONFIGS_DIR / "merging_pipeline_frame_placement_dag.yaml").read_text())["parameters"]
    for key in ("merged_root_dirname", "schema_reference_root_dirname", "neural_quality_xlsx", "nerve_metadata_csv", "forward_filled_columns",
                "camera_frame_period_ms", "exposure_ms", "lit_fraction_exponent", "max_residual_sd_ms", "warn_residual_sd_ms"):
        assert key in parameters, key
