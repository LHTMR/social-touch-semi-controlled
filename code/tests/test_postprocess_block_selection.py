"""Merged-root redirection and block exclusion of the postprocess workflow."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_SRC = Path(__file__).resolve().parent.parent / "src"
_SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
for _p in (_SRC, _SCRIPTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from _4_merging.block_selection import block_label, sidecar_path, split_blocks
from primary_processing.models.kinect_config import KinectConfig

SESSION = "2022-06-17_ST16-05"


def _config(block_id: str = "block-order-02") -> KinectConfig:
    return KinectConfig(
        config_data={
            "session_id": SESSION, "block_id": block_id, "objects_to_track": ["a"],
            "source_video": "v.mkv", "stimulus_metadata": "s.csv", "hand_models_dir": "h",
            "video_primary_output_dir": "p", "video_processed_output_dir": "q",
            "session_primary_output_dir": "r", "session_processed_output_dir": "t",
            "session_merged_output_dir": f"3_merged/{SESSION}",
        },
        database_path=Path("root"),
    )


def _sidecar(session_dir: Path, label: str, status: str, failures: str = "") -> None:
    path = sidecar_path(session_dir, label)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"block,status,failures\n{label},{status},{failures}\n", encoding="utf-8")


def test_with_merged_root_replaces_the_root_and_keeps_the_session_folder() -> None:
    config = _config()
    moved = config.with_merged_root("3_merged_frame_placement")
    assert moved.session_merged_output_dir == Path("root") / "3_merged_frame_placement" / SESSION
    assert config.session_merged_output_dir == Path("root") / "3_merged" / SESSION
    assert moved.block_id == config.block_id and moved.source_video == config.source_video


def test_with_merged_root_none_is_a_no_op() -> None:
    config = _config()
    assert config.with_merged_root(None) is config


def test_failed_placement_is_excluded_with_its_reason(tmp_path: Path) -> None:
    good, bad, unplaced = (block_label(SESSION, f"block-order-0{i}") for i in (1, 2, 3))
    _sidecar(tmp_path, good, "pass")
    _sidecar(tmp_path, bad, "fail", "residual SD 9 ms >= 8 ms")
    kept, excluded = split_blocks(
        [(good, tmp_path), (bad, tmp_path), (unplaced, tmp_path)],
        exclude_failed_placement=True, manually_excluded=[],
    )
    # A block without a sidecar is kept: the missing input is reported later.
    assert kept == [good, unplaced]
    assert [(e.label, e.reason) for e in excluded] == [(bad, "frame placement failed: residual SD 9 ms >= 8 ms")]


def test_warn_status_is_kept(tmp_path: Path) -> None:
    label = block_label(SESSION, "block-order-01")
    _sidecar(tmp_path, label, "warn", "slope")
    kept, excluded = split_blocks([(label, tmp_path)], exclude_failed_placement=True, manually_excluded=[])
    assert kept == [label] and excluded == []


def test_switch_off_keeps_failed_blocks(tmp_path: Path) -> None:
    label = block_label(SESSION, "block-order-01")
    _sidecar(tmp_path, label, "fail", "x")
    kept, excluded = split_blocks([(label, tmp_path)], exclude_failed_placement=False, manually_excluded=[])
    assert kept == [label] and excluded == []


def test_manual_exclusion_list(tmp_path: Path) -> None:
    label = block_label(SESSION, "block-order-01")
    _sidecar(tmp_path, label, "pass")
    kept, excluded = split_blocks([(label, tmp_path)], exclude_failed_placement=False, manually_excluded=[label])
    assert kept == [] and excluded[0].reason == "listed in excluded_blocks"


def test_malformed_sidecar_raises(tmp_path: Path) -> None:
    label = block_label(SESSION, "block-order-01")
    path = sidecar_path(tmp_path, label)
    path.parent.mkdir(parents=True)
    path.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError):
        split_blocks([(label, tmp_path)], exclude_failed_placement=True, manually_excluded=[])
