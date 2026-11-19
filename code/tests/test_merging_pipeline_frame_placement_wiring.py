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
for name in ("merging_pipeline_neuron_to_kinect_auto_dag.yaml", "merging_pipeline_frame_placement_dag.yaml"):
    dag = DagConfigHandler(configs / name)
    dag.parameters["neural_quality_xlsx"] = str(xlsx)
    calls.clear()
    result = m.run_single_session_pipeline(config, dag)
    out[name] = {
        "status": result.status, "error": result.error,
        "result_dir": str(result.session_merged_output_dir), "calls": list(calls),
        "root_param": dag.get_parameter("merged_root_dirname"),
    }
out["default_paths"] = {k: str(v) for k, v in m.resolve_filenames(config).items()}
out["new_paths"] = {k: str(v) for k, v in m.resolve_filenames(config, "3_merged_frame_placement").items()}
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


def test_existing_dag_keeps_default_root_and_tasks(probe: dict) -> None:
    run = probe["merging_pipeline_neuron_to_kinect_auto_dag.yaml"]
    assert run["status"] == "success", run["error"]
    assert run["root_param"] is None
    assert [c[0] for c in run["calls"]] == [
        "unify_dataset", "filter_by_neural_quality", "filter_contact_depth_field_by_neural_quality"]
    assert all("/3_merged/" in _norm(c[1]) and "3_merged_frame_placement" not in c[1] for c in run["calls"])
    assert _norm(run["result_dir"]).endswith("/3_merged/2022-06-17_ST16-05")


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
    root = "/3_merged_frame_placement/2022-06-17_ST16-05"
    for key in ("session_merged_dir", "output_path", "filtered_csv_path",
                "depth_field_output_path", "frame_placement_sidecar_path"):
        assert root in new[key], key
    assert new["output_path"].endswith(old["output_path"].rsplit("/", 1)[1])
    assert "/frame_placement/" in new["frame_placement_sidecar_path"]
    # Inputs and the schema reference stay on the existing merge output.
    for key in ("kinect_path", "nerve_path", "nerve_block_order_path", "roi_clip_path", "depth_field_path"):
        assert new[key] == old[key], key
    assert new["schema_reference_path"] == old["output_path"]
    assert "/2_block-order/" in new["nerve_block_order_path"]


def test_frame_placement_dag_replaces_unify_dataset(probe: dict) -> None:
    run = probe["merging_pipeline_frame_placement_dag.yaml"]
    assert run["status"] == "success", run["error"]
    assert run["root_param"] == "3_merged_frame_placement"
    assert [c[0] for c in run["calls"]] == [
        "place_frames_on_nerve_ttl", "filter_by_neural_quality", "filter_contact_depth_field_by_neural_quality"]
    assert all("/3_merged_frame_placement/" in _norm(c[1]) for c in run["calls"])
    assert "/frame_placement/" in _norm(run["calls"][0][2])
    assert _norm(run["result_dir"]).endswith("/3_merged_frame_placement/2022-06-17_ST16-05")


def test_frame_placement_dag_parameters_load() -> None:
    """Every key the task configuration needs is present in the shipped YAML."""
    import yaml

    parameters = yaml.safe_load((CONFIGS_DIR / "merging_pipeline_frame_placement_dag.yaml").read_text())["parameters"]
    for key in ("merged_root_dirname", "neural_quality_xlsx", "nerve_metadata_csv", "forward_filled_columns",
                "camera_frame_period_ms", "exposure_ms", "lit_fraction_exponent", "max_residual_sd_ms", "warn_residual_sd_ms"):
        assert key in parameters, key
