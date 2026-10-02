"""Tests for the postprocessing forearm-of-reference selection.

``fetch_forearm_of_reference._find_forearm_ply`` must follow the forearm ROI
metadata: one snapshot -> that snapshot's ``_with_normals.ply``; two or more ->
``{session}_unified_registered.ply`` whose transforms list exactly those
snapshots. Every other situation raises. The staging step must refuse to keep a
staged copy that is not byte-identical to the designated reference.

Regression: 2022-06-22_ST18-01 had a stale pre-annotation snapshot
(``frame_0011.ply``) that the former "first ``*.ply`` alphabetically" fallback
picked although the metadata listed only frame 90.
"""
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

SESSION = "2099-01-01_ST99-01"
VIDEO = f"{SESSION}_semicontrolled_block-order01_kinect"


@pytest.fixture
def fetch(monkeypatch):
    """Import the stage script by path (the ``utils`` root is stubbed in conftest)."""
    utils = sys.modules["utils"]
    for attribute in ("DagConfigHandler", "TaskExecutor", "path_tools"):
        monkeypatch.setattr(utils, attribute, object(), raising=False)
    path = (Path(__file__).resolve().parents[1] / "scripts" / "_5_postprocessing"
            / "fetch_forearm_of_reference.py")
    spec = importlib.util.spec_from_file_location("_test_fetch_forearm", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "_test_fetch_forearm", module)
    spec.loader.exec_module(module)
    return module


def _entry(video_stem: str, frame_ids):
    return {
        "video_filename": f"{video_stem}.mp4",
        "frame_ids": list(frame_ids),
        "representative_frame_id": min(frame_ids),
        "region_of_interest": {"top_left_corner": {"x": 0, "y": 0},
                               "bottom_right_corner": {"x": 1, "y": 1}},
        "frame_width": 2, "frame_height": 2, "fps": 30.0, "nframes": 100,
        "fourcc_str": "fmp4",
    }


def _set_mtime(path: Path, seconds: float) -> None:
    os.utime(path, (seconds, seconds))


class _Session:
    """A synthetic ``2_processed/<session>/forearm_pointclouds`` directory."""

    def __init__(self, root: Path):
        self.processed = root / "2_processed" / SESSION
        self.merged = root / "3_merged" / SESSION
        self.dir = self.processed / "forearm_pointclouds"
        self.dir.mkdir(parents=True)
        self.metadata = self.dir / f"{SESSION}_arm_roi_metadata.json"
        self.unified = self.dir / f"{SESSION}_unified_registered.ply"
        self.transforms = self.dir / f"{SESSION}_registration_transforms.json"

    def config(self, session_id: str = SESSION):
        return SimpleNamespace(session_id=session_id,
                               session_processed_output_dir=self.processed,
                               session_merged_output_dir=self.merged)

    def write_metadata(self, entries, mtime: float = 1_000.0) -> None:
        self.metadata.write_text(json.dumps(entries))
        _set_mtime(self.metadata, mtime)

    def write_ply(self, name: str, content: bytes = b"ply", mtime: float = 2_000.0) -> Path:
        path = self.dir / name
        path.write_bytes(content)
        _set_mtime(path, mtime)
        return path

    def write_transforms(self, keys) -> None:
        self.transforms.write_text(json.dumps(
            {"transforms": {k: {"matrix_4x4": [], "fitness": 1.0} for k in keys}}))


@pytest.fixture
def session(tmp_path):
    return _Session(tmp_path)


# ------------------------------------------------------------ correct selection

def test_single_snapshot_selects_its_with_normals_ply(fetch, session):
    session.write_metadata([_entry(VIDEO, [90])])
    # The regression layout: a stale snapshot that sorts first alphabetically.
    session.write_ply(f"{VIDEO}_frame_0011.ply", b"stale", mtime=500.0)
    session.write_ply(f"{VIDEO}_frame_0090.ply")
    expected = session.write_ply(f"{VIDEO}_frame_0090_with_normals.ply")

    assert fetch._find_forearm_ply([session.config()]) == expected


def test_single_averaged_snapshot_uses_averaged_stem(fetch, session):
    session.write_metadata([_entry(VIDEO, [10, 11, 12])])
    expected = session.write_ply(f"{VIDEO}_frames_0010-0012_avg_N3_with_normals.ply")

    assert fetch._find_forearm_ply([session.config()]) == expected


def test_multi_snapshot_selects_unified_ply(fetch, session):
    other = f"{SESSION}_semicontrolled_block-order02_kinect"
    session.write_metadata([_entry(VIDEO, [5, 6]), _entry(other, [0])])
    session.write_transforms([f"{VIDEO}:5", f"{other}:0"])
    session.write_ply(f"{VIDEO}_frames_0005-0006_avg_N2_with_normals.ply")
    expected = session.write_ply(session.unified.name)

    assert fetch._find_forearm_ply([session.config(), session.config()]) == expected


# ----------------------------------------------------------- missing reference

def test_missing_metadata_raises(fetch, session):
    session.write_ply(f"{VIDEO}_frame_0011.ply")
    with pytest.raises(FileNotFoundError, match="arm_roi_metadata.json"):
        fetch._find_forearm_ply([session.config()])


def test_empty_metadata_raises(fetch, session):
    session.write_metadata([])
    with pytest.raises(ValueError, match="lists no snapshot"):
        fetch._find_forearm_ply([session.config()])


def test_single_snapshot_missing_ply_raises_and_names_candidates(fetch, session):
    session.write_metadata([_entry(VIDEO, [90])])
    session.write_ply(f"{VIDEO}_frame_0011.ply")
    with pytest.raises(FileNotFoundError, match=r"frame_0090_with_normals\.ply.*frame_0011\.ply"):
        fetch._find_forearm_ply([session.config()])


def test_multi_snapshot_without_unified_raises(fetch, session):
    other = f"{SESSION}_semicontrolled_block-order02_kinect"
    session.write_metadata([_entry(VIDEO, [5]), _entry(other, [7])])
    session.write_ply(f"{VIDEO}_frame_0005_with_normals.ply")
    session.write_ply(f"{other}_frame_0007_with_normals.ply")
    with pytest.raises(FileNotFoundError, match="unified_registered.ply"):
        fetch._find_forearm_ply([session.config()])


# --------------------------------------------------------- ambiguous candidates

def test_single_snapshot_with_leftover_unified_raises(fetch, session):
    session.write_metadata([_entry(VIDEO, [90])])
    session.write_ply(f"{VIDEO}_frame_0090_with_normals.ply")
    session.write_ply(session.unified.name)
    with pytest.raises(ValueError, match="Ambiguous forearm reference"):
        fetch._find_forearm_ply([session.config()])


def test_duplicate_metadata_snapshots_raise(fetch, session):
    session.write_metadata([_entry(VIDEO, [90]), _entry(VIDEO, [90])])
    with pytest.raises(ValueError, match="duplicate"):
        fetch._find_forearm_ply([session.config()])


def test_configs_from_different_sessions_raise(fetch, session):
    session.write_metadata([_entry(VIDEO, [90])])
    session.write_ply(f"{VIDEO}_frame_0090_with_normals.ply")
    with pytest.raises(ValueError, match="disagree"):
        fetch._find_forearm_ply([session.config(), session.config("2099-01-02_ST99-02")])


# -------------------------------------------------------------- stale reference

def test_single_snapshot_ply_older_than_metadata_raises(fetch, session):
    session.write_metadata([_entry(VIDEO, [90])], mtime=3_000.0)
    session.write_ply(f"{VIDEO}_frame_0090_with_normals.ply", mtime=2_000.0)
    with pytest.raises(ValueError, match="Stale forearm reference"):
        fetch._find_forearm_ply([session.config()])


def test_transforms_for_other_snapshots_raise(fetch, session):
    other = f"{SESSION}_semicontrolled_block-order02_kinect"
    session.write_metadata([_entry(VIDEO, [5]), _entry(other, [7])])
    session.write_transforms([f"{VIDEO}:5", f"{other}:3"])
    session.write_ply(session.unified.name)
    with pytest.raises(ValueError, match="Stale forearm reference.*registers"):
        fetch._find_forearm_ply([session.config()])


def test_unified_older_than_metadata_raises(fetch, session):
    other = f"{SESSION}_semicontrolled_block-order02_kinect"
    session.write_metadata([_entry(VIDEO, [5]), _entry(other, [7])], mtime=3_000.0)
    session.write_transforms([f"{VIDEO}:5", f"{other}:7"])
    session.write_ply(session.unified.name, mtime=2_000.0)
    with pytest.raises(ValueError, match="Stale forearm reference"):
        fetch._find_forearm_ply([session.config()])


# ------------------------------------------------------------------ staging step

def test_staged_copy_of_other_forearm_raises_without_force(fetch, session):
    session.write_metadata([_entry(VIDEO, [90])])
    session.write_ply(f"{VIDEO}_frame_0090_with_normals.ply", b"frame 90")
    out = session.merged / "forearm_source"
    out.mkdir(parents=True)
    staged = out / f"{SESSION}_forearm.ply"
    # Staged long after the source: an mtime check alone would call it up to date.
    staged.write_bytes(b"frame 11")
    _set_mtime(staged, 9_000.0)

    with pytest.raises(ValueError, match="Stale staged forearm"):
        fetch.fetch_forearm_of_reference([session.config()], out)
    assert staged.read_bytes() == b"frame 11"

    assert fetch.fetch_forearm_of_reference(
        [session.config()], out, force_processing=True) == staged
    assert staged.read_bytes() == b"frame 90"


def test_identical_staged_copy_is_kept(fetch, session):
    session.write_metadata([_entry(VIDEO, [90])])
    session.write_ply(f"{VIDEO}_frame_0090_with_normals.ply", b"frame 90")
    out = session.merged / "forearm_source"

    staged = fetch.fetch_forearm_of_reference([session.config()], out)
    assert staged.read_bytes() == b"frame 90"
    _set_mtime(staged, 9_000.0)

    assert fetch.fetch_forearm_of_reference([session.config()], out) == staged
    assert staged.stat().st_mtime == 9_000.0
