"""The neural_quality_xlsx value in the merging DAG configs is relative to the project data root.

The entry script resolves it as ``session_merged_output_dir.parents[1] / value``
(the script is not importable here, so that one line is replicated).
"""

from pathlib import Path

import pytest
import yaml

CONFIGS_DIR = Path(__file__).resolve().parents[2] / "configs"
XLSX_NAME = "semicontrolled_data-collection_quality-check.xlsx"


def _find_value(node, key):
    if isinstance(node, dict):
        for k, v in node.items():
            if k == key:
                return v
            found = _find_value(v, key)
            if found is not None:
                return found
    elif isinstance(node, list):
        for v in node:
            found = _find_value(v, key)
            if found is not None:
                return found
    return None


@pytest.mark.parametrize(
    "config_name",
    [
        "merging_pipeline_frame_placement_dag.yaml",
        "merging_pipeline_neuron_to_kinect_auto_dag.yaml",
    ],
)
def test_relative_quality_xlsx_resolves_from_data_root(tmp_path, config_name):
    session_dir = tmp_path / "02_data" / "semi-controlled" / "3_merged" / "session-a"
    session_dir.mkdir(parents=True)
    xlsx = tmp_path / "03_metadata" / XLSX_NAME
    xlsx.parent.mkdir()
    xlsx.write_bytes(b"")

    with open(CONFIGS_DIR / config_name, encoding="utf-8") as f:
        value = _find_value(yaml.safe_load(f), "neural_quality_xlsx")

    assert value and not Path(value).is_absolute()
    # Same logic as merging_pipeline_neuron_to_kinect_auto.py (filter_by_neural_quality).
    resolved = (session_dir.parents[1] / Path(value)).resolve()
    assert resolved == xlsx.resolve()
