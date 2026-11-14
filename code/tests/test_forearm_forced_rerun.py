"""Forced or stale non-interactive reruns of the forearm steps must rewrite outputs.

Regression for three shortcuts that, when the outputs already existed, refreshed
their mtimes and returned instead of recomputing:

* ``extract_forearm(interactive=False)`` - ``ArmSegmentation.was_modified`` is
  only set by the GUI, so a forced non-interactive re-extraction
  (``reextract_forearms_with_parallax.py``) kept the old PLY;
* ``clean_forearm_pointcloud`` and ``define_forearm_mesh`` - kept the old
  cleaned cloud / mesh even when forced or when their input PLY had changed.
"""

import importlib.util
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

o3d = pytest.importorskip("open3d")

_STEP_DIR = (Path(__file__).resolve().parents[1]
             / "scripts" / "_3_preprocessing" / "_3_forearm_extraction")


def _load(name: str, monkeypatch):
    """Load one step module from its file, without the package __init__ (which imports every GUI)."""
    spec = importlib.util.spec_from_file_location(f"_forced_rerun_{name}", _STEP_DIR / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_cloud(path: Path, xyz: np.ndarray) -> None:
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz.astype(float)))
    pc.colors = o3d.utility.Vector3dVector(np.full((len(xyz), 3), 0.5))
    assert o3d.io.write_point_cloud(str(path), pc)


def _grid(n: int, z: float) -> np.ndarray:
    g = np.stack(np.meshgrid(np.arange(n), np.arange(n)), -1).reshape(-1, 2).astype(float)
    return np.c_[g, np.full(len(g), z) + 0.01 * g[:, 0] ** 2]


def _age(*paths: Path) -> None:
    """Make files look old so a freshly written input is newer than them."""
    for p in paths:
        os.utime(p, (1_000_000_000, 1_000_000_000))


# --------------------------------------------------------------- clean ----

@pytest.fixture
def clean_mod(monkeypatch):
    stub = types.ModuleType("utils.gui.visualize_point_cloud_comparison")
    stub.visualize_point_cloud_comparison = lambda **_: None
    monkeypatch.setitem(sys.modules, "utils.gui.visualize_point_cloud_comparison", stub)
    return _load("clean_forearm_pointcloud", monkeypatch)


@pytest.mark.parametrize("force", [True, False])
def test_clean_rewrites_existing_output_when_input_changed(clean_mod, tmp_path, force):
    src, out, meta = tmp_path / "raw.ply", tmp_path / "cleaned.ply", tmp_path / "stats.json"
    _write_cloud(src, _grid(5, 100.0))
    clean_mod.clean_forearm_pointcloud(src, out, meta)
    assert len(o3d.io.read_point_cloud(str(out)).points) == 25

    _age(out, meta)
    _write_cloud(src, _grid(7, 200.0))           # new input, newer than the outputs
    clean_mod.clean_forearm_pointcloud(src, out, meta, force_processing=force)
    pts = np.asarray(o3d.io.read_point_cloud(str(out)).points)
    assert len(pts) == 49 and pts[:, 2].min() >= 200.0


# ---------------------------------------------------------------- mesh ----

def test_mesh_forced_rerun_rewrites_existing_mesh(monkeypatch, tmp_path):
    mesh_mod = _load("define_forearm_mesh", monkeypatch)
    src, out = tmp_path / "normals.ply", tmp_path / "mesh.obj"
    _write_cloud(src, _grid(5, 100.0))
    mesh_mod.define_forearm_mesh(src, output_path=out, show=False)
    _age(out)
    _write_cloud(src, _grid(7, 200.0))
    m = mesh_mod.define_forearm_mesh(src, output_path=out, show=False, force_processing=True)
    assert m is not None and len(m.vertices) == 49
    v = [l for l in out.read_text().splitlines() if l.startswith("v ")]
    assert len(v) == 49


# ------------------------------------------------------------- extract ----

def test_extract_non_interactive_saves_over_existing_outputs(monkeypatch, tmp_path):
    saved = {}

    class _Frame:
        def generate_o3d_point_cloud(self):
            return "full-cloud"

        def convert_xy_to_xyz(self, xy):
            return np.array([float(xy[0]), float(xy[1]), 500.0])

    class _MKV:
        def __init__(self, *_a, **_k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def __getitem__(self, _i):
            return _Frame()

    class _Seg:
        def __init__(self, params, interactive=False):
            self.params, self.was_modified = params, False

        def preprocess(self, pcd, *_a):
            return pcd

        def extract_arm(self, pcd, *_a):
            return "new-arm-cloud"

    class _PCHandler:
        @staticmethod
        def save(pcd, output_path):
            saved["ply"] = pcd
            Path(output_path).write_text("NEW")

    class _ParamsHandler:
        @staticmethod
        def load(_p):
            return {"color_skin_filter": {}}

        @staticmethod
        def save(params, path):
            saved["params"] = params
            Path(path).write_text("{}")

    common = types.ModuleType("preprocessing.common")
    common.KinectMKV, common.KinectFrame, common.PointCloudDataHandler = _MKV, _Frame, _PCHandler
    fe = types.ModuleType("preprocessing.forearm_extraction")
    fe.__path__ = []
    for n in ("ForearmFrameParametersFileHandler", "ForearmParameters", "RegionOfInterest"):
        setattr(fe, n, object)
    fe.ArmSegmentation, fe.ForearmSegmentationParamsFileHandler = _Seg, _ParamsHandler
    da = types.ModuleType("preprocessing.forearm_extraction.depth_averaging")
    da.FrameDepthAverager = object
    monkeypatch.setitem(sys.modules, "preprocessing.common", common)
    monkeypatch.setitem(sys.modules, "preprocessing.forearm_extraction", fe)
    monkeypatch.setitem(sys.modules, "preprocessing.forearm_extraction.depth_averaging", da)
    pytest.importorskip("cv2")
    ext = _load("extract_participant_forearm", monkeypatch)

    ply, params = tmp_path / "arm.ply", tmp_path / "arm_extraction_params.json"
    (tmp_path / "v.mkv").write_bytes(b"")
    ply.write_text("OLD")
    params.write_text("{}")
    roi = SimpleNamespace(top_left_corner=SimpleNamespace(x=0, y=0),
                          bottom_right_corner=SimpleNamespace(x=10, y=10))
    cfg = SimpleNamespace(frame_id=0, is_averaged=False, region_of_interest=roi)
    ext.extract_forearm(str(tmp_path / "v.mkv"), cfg, str(ply), str(params),
                        interactive=False, monitor=False, force_processing=True)
    assert ply.read_text() == "NEW" and saved["ply"] == "new-arm-cloud"
