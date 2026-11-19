"""Integration tests for the per-block frame placement task (synthetic block files).

Each synthetic block has a camera CSV, a nerve CSV and a lossless ROI clip in
``tmp_path``, built by integrating a square-wave LED over exposure windows
``[T_k - E/2, T_k + E/2]`` with ``T_k = a + k*P`` and a known ``a``.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

cv2 = pytest.importorskip("cv2")

_SRC = Path(__file__).resolve().parent.parent / "src"
_SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
for _p in (_SRC, _SCRIPTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# Load utils.should_process_task from its real file (see
# test_filter_contact_depth_field_by_neural_quality.py for the reason).
_mod_name = "utils.should_process_task"
if _mod_name not in sys.modules:
    _spec = importlib.util.spec_from_file_location(_mod_name, _SRC / "utils" / "should_process_task.py")
    _mod = importlib.util.module_from_spec(_spec)
    sys.modules[_mod_name] = _mod
    _spec.loader.exec_module(_mod)

from _4_merging.place_frames_on_nerve_ttl import (
    BlockFiles,
    FramePlacementError,
    FramePlacementTaskConfig,
    place_frames_on_nerve_ttl_blocks,
)

# Values mirror configs/merging_pipeline_frame_placement_dag.yaml.
PARAMETERS = {
    "camera_frame_period_ms": 33.3446,
    "exposure_ms": 33.33,
    "gamma": 2.2,
    "lit_fraction_bounds": [0.1, 0.9],
    "min_edge_contrast": 0.3,
    "glitch_factor": 1.0,
    "local_level_frames": 6,
    "min_local_level_frames": 3,
    "pairing_window_ms": 100,
    "min_usable_edges": 1,
    "warn_residual_sd_ms": 5,
    "max_residual_sd_ms": 8,
    "slope_alert_n_se": 2,
    "coarse_correlation_downsampling": 0.1,
    "max_coarse_lag_ratio": 0.30,
}
CONFIG = FramePlacementTaskConfig.from_parameters(PARAMETERS)
ROI_SIZE = 16
OFF_LINEAR, ON_LINEAR = 0.02, 0.6  # linear-light ROI levels (fraction of full scale)


def _write_block(tmp_path: Path, label: str, a_ms: float, seed: int, ttl_jitter_ms: float = 0.0) -> BlockFiles:
    rng = np.random.default_rng(seed)
    period, exposure = CONFIG.params.frame_period_ms, CONFIG.params.exposure_ms
    edges = 700.0 + np.cumsum(rng.integers(400, 1500, size=16)).astype(float)
    n_frames = int((edges[-1] + 900.0 - a_ms) / period)
    t_frames = a_ms + np.arange(n_frames) * period
    lo, hi = t_frames - exposure / 2, t_frames + exposure / 2
    lit = np.zeros(n_frames)
    for s, e in zip(edges[0::2], edges[1::2]):
        lit += np.clip(np.minimum(hi, e) - np.maximum(lo, s), 0, None) / exposure
    level = OFF_LINEAR + (ON_LINEAR - OFF_LINEAR) * lit
    green = np.round(255.0 * level ** (1.0 / CONFIG.gamma)).astype(np.uint8)

    block_dir = tmp_path / label
    block_dir.mkdir()
    roi_clip = block_dir / "roi.avi"
    writer = cv2.VideoWriter(str(roi_clip), cv2.VideoWriter_fourcc(*"FFV1"), 30, (ROI_SIZE, ROI_SIZE))
    assert writer.isOpened()
    for g in green:
        frame = np.zeros((ROI_SIZE, ROI_SIZE, 3), dtype=np.uint8)
        frame[:, :, 1] = g  # BGR order: green is channel 1 either way
        writer.write(frame)
    writer.release()

    camera_csv = block_dir / "camera.csv"
    pd.DataFrame({"frame_index": np.arange(n_frames), "led_on": (lit >= 0.5).astype(float)}).to_csv(
        camera_csv, index=False
    )
    ttl_edges = np.round(edges + rng.normal(0.0, ttl_jitter_ms, size=edges.size)) if ttl_jitter_ms else edges
    time_ms = np.arange(0.0, float(np.ceil(t_frames[-1] + period)))
    ttl = np.zeros_like(time_ms)
    for s, e in zip(ttl_edges[0::2], ttl_edges[1::2]):
        ttl[(time_ms >= s) & (time_ms < e)] = 1
    nerve_csv = block_dir / "nerve.csv"
    pd.DataFrame({"Sec_FromStart": time_ms / 1000.0, "TTL_Aut": ttl.astype(int)}).to_csv(nerve_csv, index=False)
    return BlockFiles(label, camera_csv, nerve_csv, roi_clip, tmp_path / "out" / f"{label}_frame_placement.csv")


@pytest.fixture()
def blocks(tmp_path):
    return {
        "b1": _write_block(tmp_path, "b1", a_ms=123.4, seed=1),
        "b2": _write_block(tmp_path, "b2", a_ms=-57.9, seed=2),
        "bad": _write_block(tmp_path, "bad", a_ms=40.0, seed=3, ttl_jitter_ms=25.0),
        "b3": _write_block(tmp_path, "b3", a_ms=301.2, seed=4),
    }


def test_passing_blocks_recover_offset_and_write_sidecars(blocks):
    good = [blocks[k] for k in ("b1", "b2", "b3")]
    records = place_frames_on_nerve_ttl_blocks(good, CONFIG)
    for block, a_true in zip(good, (123.4, -57.9, 301.2)):
        sidecar = pd.read_csv(block.sidecar_csv)
        assert len(sidecar) == 1 and sidecar.loc[0, "block"] == block.label
        assert sidecar.loc[0, "status"] != "fail"
        assert abs(sidecar.loc[0, "a_ms"] - a_true) < 1.0
        assert sidecar.loc[0, "n_edges_used"] >= 10
        assert sidecar.loc[0, "residual_sd_ms"] < 1.0
        assert sidecar.loc[0, "period_ms"] == pytest.approx(33.3446)
    assert [r["block"] for r in records] == ["b1", "b2", "b3"]


def test_one_failing_block_is_listed_after_all_blocks_ran(blocks):
    order = [blocks[k] for k in ("b1", "bad", "b2", "b3")]
    with pytest.raises(FramePlacementError) as info:
        place_frames_on_nerve_ttl_blocks(order, CONFIG)
    err = info.value
    assert [label for label, _ in err.failures] == ["bad"]
    assert "residual SD" in err.failures[0][1] and "bad" in str(err)
    # every block was evaluated: the blocks after the failing one have sidecars too
    for b in order:
        assert b.sidecar_csv.exists()
    assert pd.read_csv(blocks["bad"].sidecar_csv).loc[0, "status"] == "fail"
    assert sorted(r["block"] for r in err.records) == ["b1", "b2", "b3", "bad"]

    # a rerun reuses the sidecars and still lists the failure
    stamp = blocks["b1"].sidecar_csv.stat().st_mtime_ns
    with pytest.raises(FramePlacementError) as again:
        place_frames_on_nerve_ttl_blocks(order, CONFIG)
    assert [label for label, _ in again.value.failures] == ["bad"]
    assert blocks["b1"].sidecar_csv.stat().st_mtime_ns == stamp


def test_input_error_is_collected_with_its_reason(blocks):
    camera = pd.read_csv(blocks["b2"].camera_csv)
    camera.iloc[:-1].to_csv(blocks["b2"].camera_csv, index=False)  # one frame fewer than the clip
    with pytest.raises(FramePlacementError) as info:
        place_frames_on_nerve_ttl_blocks([blocks["b1"], blocks["b2"]], CONFIG)
    ((label, reason),) = info.value.failures
    assert label == "b2" and "frames" in reason
    assert blocks["b1"].sidecar_csv.exists() and not blocks["b2"].sidecar_csv.exists()


def test_missing_configuration_key_is_named():
    partial = {k: v for k, v in PARAMETERS.items() if k != "exposure_ms"}
    with pytest.raises(KeyError, match="exposure_ms"):
        FramePlacementTaskConfig.from_parameters(partial)
