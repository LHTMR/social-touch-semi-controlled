"""ArmSegmentation colour-filter keys: old HSV keys raise, new keys filter."""

import colorsys
import importlib
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

_MODULE = "preprocessing.forearm_extraction.arm_segmentation"


class _FakeCloud:
    """Duck-typed point cloud: only what _apply_skin_color_filter touches."""

    def __init__(self, colors):
        self.colors = np.asarray(colors, dtype=float)

    def select_by_index(self, idx):
        return _FakeCloud(self.colors[idx])


@pytest.fixture(scope="module")
def arm_segmentation_cls():
    """Import ArmSegmentation; stub open3d / matplotlib only if not installed.

    The colour filter itself is pure NumPy, so the tests run without the
    Open3D SDK. Stubs are removed from sys.modules afterwards.
    """
    injected = []
    for name in ("open3d", "matplotlib", "matplotlib.pyplot"):
        try:
            importlib.import_module(name)
        except ImportError:
            # MagicMock: annotations like o3d.geometry.PointCloud are evaluated at import
            sys.modules[name] = MagicMock(name=name) if name == "open3d" else types.ModuleType(name)
            injected.append(name)
    if "matplotlib" in injected:
        sys.modules["matplotlib"].pyplot = sys.modules["matplotlib.pyplot"]
    try:
        cls = importlib.import_module(_MODULE).ArmSegmentation
        yield cls
    finally:
        sys.modules.pop(_MODULE, None)
        for name in injected:
            sys.modules.pop(name, None)


def _hue_cloud(hues_deg, s=0.5, v=0.8):
    """Cloud with one point per hue (degrees) at fixed S and V."""
    return _FakeCloud([colorsys.hsv_to_rgb(h / 360.0, s, v) for h in hues_deg])


def _selected_hues(cls, h_range, hues):
    seg = cls(
        params={"color_skin_filter": {
            "hsv_h_range": h_range,
            "hsv_s_range": [0.0, 1.0],
            "hsv_v_range": [0.0, 1.0],
        }},
        interactive=False,
    )
    out = seg._apply_skin_color_filter(_hue_cloud(hues), seg.params["color_skin_filter"])
    selected = np.asarray(out.colors)
    return sorted(round(colorsys.rgb_to_hsv(*c)[0] * 360.0) % 360 for c in selected)


@pytest.mark.parametrize("key", ["hsv_lower_bound", "hsv_upper_bound"])
def test_old_key_raises(key, arm_segmentation_cls):
    with pytest.raises(ValueError) as exc:
        arm_segmentation_cls(params={"color_skin_filter": {key: [0.0, 0.0, 0.0]}}, interactive=False)
    msg = str(exc.value)
    assert key in msg
    for new in ("hsv_h_range", "hsv_s_range", "hsv_v_range"):
        assert new in msg


def test_both_old_keys_are_named(arm_segmentation_cls):
    with pytest.raises(ValueError) as exc:
        arm_segmentation_cls(
            params={"color_skin_filter": {
                "hsv_lower_bound": [0, 0, 0.65], "hsv_upper_bound": [360, 0.5, 1.0]}},
            interactive=False,
        )
    assert "hsv_lower_bound" in str(exc.value) and "hsv_upper_bound" in str(exc.value)


def test_new_keys_load(arm_segmentation_cls):
    seg = arm_segmentation_cls(
        params={"color_skin_filter": {
            "hsv_h_range": [0, 360], "hsv_s_range": [0.0, 0.5], "hsv_v_range": [0.65, 1.0]}},
        interactive=False,
    )
    csf = seg.params["color_skin_filter"]
    assert csf["hsv_h_range"] == [0, 360]
    assert csf["hsv_s_range"] == [0.0, 0.5]
    assert csf["hsv_v_range"] == [0.65, 1.0]
    assert "hsv_lower_bound" not in csf and "hsv_upper_bound" not in csf


def test_no_params_uses_defaults(arm_segmentation_cls):
    seg = arm_segmentation_cls(interactive=False)
    assert seg.params["color_skin_filter"]["hsv_h_range"] == [335, 25]


def test_full_hue_range_selects_every_hue(arm_segmentation_cls):
    hues = list(range(0, 360, 15))
    assert _selected_hues(arm_segmentation_cls, [0, 360], hues) == hues


def test_wrapping_hue_range_selects_arc_across_zero(arm_segmentation_cls):
    hues = list(range(0, 360, 15))
    expected = [h for h in hues if h >= 335 or h <= 25]
    assert _selected_hues(arm_segmentation_cls, [335, 25], hues) == expected
    assert 0 in expected and 345 in expected and 180 not in expected


def test_shipped_forearm_config_uses_new_keys(arm_segmentation_cls):
    pytest.importorskip("ruamel.yaml")
    from ruamel.yaml import YAML

    cfg_path = (Path(__file__).resolve().parents[1] / "scripts" / "_3_preprocessing"
                / "_3_forearm_extraction" / "config.yaml")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = YAML(typ="rt").load(f)
    csf = dict(cfg["segmentation_params"]["color_skin_filter"])
    assert [float(x) for x in csf["hsv_h_range"]] == [0.0, 360.0]
    assert [float(x) for x in csf["hsv_s_range"]] == [0.0, 0.5]
    assert [float(x) for x in csf["hsv_v_range"]] == [0.65, 1.0]
    arm_segmentation_cls(params={"color_skin_filter": csf}, interactive=False)  # must not raise
