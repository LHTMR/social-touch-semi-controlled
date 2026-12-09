"""Tests of the canonical postprocessing stage ``interpolate_contacts_on_forearm``.

Phase 5 of docs/development/plans/active/contact-interpolation-import.md
(Decisions L-P). Synthetic fixtures only:

* the stage outputs of one block: the CSV (the input plus one flag column),
  the byte copy of the measured sidecar, the interpolated depth field (schema
  ``contact_depth_field_interpolated`` v2) and its reader, CSV <-> parquet
  consistency, verbatim measured rows, the nerve-span exclusion and the zero
  head (Decision P);
* the review harness's outputs stay byte-identical after the morph refactor;
* ``aggregate_session`` (Decision N) and its raises;
* the workflow's empty-list guard and batch failure summary (Decision O), and
  the stage order of the workflow script against its DAG YAML.
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("plyfile")

import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "code" / "src"
SCRIPTS_DIR = REPO_ROOT / "code" / "scripts"
WORKFLOW_SCRIPT = SCRIPTS_DIR / "postprocess_workflow_kinect_auto.py"
WORKFLOW_YAML = REPO_ROOT / "configs" / "postprocess_workflow_kinect_auto_dag.yaml"
REVIEW_YAML = REPO_ROOT / "configs" / "contact_interpolation_review_dag.yaml"
for _p in (SRC_DIR, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def _load_module(name: str, path: Path):
    """Load one module from its file, bypassing a heavy package ``__init__``."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# conftest stubs the 'utils' package root; load the real leaf the stage uses.
_load_module("utils.should_process_task", SRC_DIR / "utils" / "should_process_task.py")

from postprocessing.contact_interpolation import (  # noqa: E402
    InterpolationParams,
    build_surface_model,
    read_block_depth_field,
    read_session_depth_field,
)
from postprocessing.contact_interpolation.interpolation_rules import (  # noqa: E402
    clip_anchors_to_nerve_span,
    nerve_recorded_span,
)
from postprocessing.contact_interpolation.pipeline_stage import (  # noqa: E402
    FEATURE_1KHZ_COLUMNS,
    FEATURE_SOURCE_COLUMNS,
    BlockStageOutputs,
    interpolate_block_on_forearm,
)
from postprocessing.depth_field_stage_io import (  # noqa: E402
    depth_field_path_for_csv,
    interpolated_depth_field_path_for_csv,
)


# ------------------------------------------------------------ synthetic block

ROWS_PER_GAP = 33
GRID_X, GRID_Y = 24, 5
SPACING = 1.37
X0, Y0, Z0 = -3.21, 0.46, 12.083
# Per anchor: grid points in cell order (a repeat = a duplicate contact point).
ANCHORS = [
    [],                                   # frame 20: no contact
    [(2, 2)],                             # 21: onset gap before
    [(4, 2), (4, 2)],                     # 22: duplicate point
    [(7, 2), (8, 2)],                     # 23
    [(11, 2), (11, 3)],                   # 24
    [(13, 2)],                            # 26: frame skip before
    [(15, 2), (16, 2), (16, 3)],          # 27
    [],                                   # 28: offset gap before
    [(18, 2)],                            # 29
    [(20, 2)],                            # 30
]
FRAMES = [20, 21, 22, 23, 24, 26, 27, 28, 29, 30]
# touch_scope 'any': the pre-Decision 54 rule, so every test written before it
# (the pinned SHA-256 below included) checks that 'any' reproduces it exactly.
PARAMS = InterpolationParams(k_neighbours=8, cluster_eps_mm=4.0, min_cluster_size=3,
                             contact_mode="auto", precision_decimals=1,
                             max_surface_distance_mm=15.0, geodesic_cache_sources=50,
                             touch_scope="any")
# SHA-256 of the review harness's interpolated CSV for build_block(), written by
# the code before the morph table refactor (Decision M): the review outputs must
# not change.
REVIEW_CSV_SHA256 = {
    "default": "15ba5ca0a7c94f71c0bced6858da04f48e5a175d2c563c81e2beee250bb239ec",
    "nan_tail_40": "c88fe586637f27bc7daa3f3dd378e386c6e7833019153c320dc8996a2c7cbf28",
}


def strip_vertices() -> np.ndarray:
    xs, ys = np.meshgrid(np.arange(GRID_X + 1) * SPACING + X0, np.arange(GRID_Y + 1) * SPACING + Y0)
    zs = Z0 + 0.05 * np.sin(xs)
    return np.column_stack([xs.ravel(), ys.ravel(), zs.ravel()])


def vid(ix: int, iy: int) -> int:
    return iy * (GRID_X + 1) + ix


def depth_of(frame: int, j: int) -> float:
    return -(0.25 + 0.5 * (frame % 5) + 0.125 * j)


def exact_grid_vertices() -> np.ndarray:
    """A grid whose coordinates are exact in float32 and at one decimal (Decision 39 tests)."""
    xs, ys = np.meshgrid(np.arange(GRID_X + 1) * 1.5 + 0.5, np.arange(GRID_Y + 1) * 1.5 - 2.0)
    zs = 12.0 + 0.5 * (np.arange(GRID_X + 1)[None, :] % 2) + 0.0 * ys
    return np.column_stack([xs.ravel(), ys.ravel(), zs.ravel()])


def build_block(directory: Path, *, session="S", block="01", lead=3, tail=2,
                zero_head=0, nan_tail_rows=0, time_start=0.5, meta_overrides=None,
                exact_grid=False, touch_labels=None, feature_columns=True):
    """A ``blocks_rf_centered``-like block: CSV + measured sidecar + forearm PLY.

    The first ``zero_head`` rows get a nerve time of exactly 0.0 (anchors among
    them included); the last ``nan_tail_rows`` rows get a NaN nerve time. With
    ``exact_grid``, the forearm is :func:`exact_grid_vertices` and the measured
    positions are the vertices themselves, so the CSV cells, the sidecar and
    the rounded filled cells hold the same numbers. ``touch_labels`` gives the
    ``single_touch_id`` of each anchor (default: all 1, one touch); the other
    rows hold NaN, as in the merged CSVs. With ``feature_columns`` (default),
    the 30 Hz contact features vary per anchor (:func:`anchor_features`) and
    ``contact_area`` / ``contact_location_{x,y,z}`` are added; without it the
    CSV is the one the pinned review SHA-256 was written for. Returns
    ``(csv, parquet, ply, vertices)``.
    """
    import plyfile

    vertices = exact_grid_vertices() if exact_grid else strip_vertices()
    directory.mkdir(parents=True, exist_ok=True)
    ply = directory / f"{session}_forearm.ply"
    data = np.array([tuple(v) for v in vertices], dtype=[("x", "f8"), ("y", "f8"), ("z", "f8")])
    plyfile.PlyData([plyfile.PlyElement.describe(data, "vertex")]).write(str(ply))

    n_rows = lead + (len(ANCHORS) - 1) * (ROWS_PER_GAP + 1) + 1 + tail
    contact = np.full(n_rows, np.nan, dtype=object)
    frame_index = np.full(n_rows, np.nan)
    single_touch_id = np.full(n_rows, np.nan)
    labels = [1] * len(ANCHORS) if touch_labels is None else list(touch_labels)
    records = []
    for k, (points, f) in enumerate(zip(ANCHORS, FRAMES)):
        row = lead + k * (ROWS_PER_GAP + 1)
        coords = [vertices[vid(*p)] for p in points]
        contact[row] = "[" + " ".join(f"[{x:.1f} {y:.1f} {z:.1f}]" for x, y, z in coords) + "]"
        frame_index[row] = f
        single_touch_id[row] = labels[k]
        for j, p in enumerate(points):
            records.append((f, vid(*p), depth_of(f, j)))
    times = time_start + np.arange(n_rows) / 1000.0
    times[:zero_head] = 0.0
    if nan_tail_rows:
        times[-nan_tail_rows:] = np.nan
    frame = pd.DataFrame({
        "time_nerve": times,
        "frame_index": frame_index,
        "contact_points": contact,
        "Nerve_spike": (np.arange(n_rows) % 7 == 0).astype(int),
        "contact_depth": np.where(pd.isna(frame_index), np.nan, 1.23456789),
        "single_touch_id": single_touch_id,
    })
    if feature_columns:
        features = np.full((n_rows, 6), np.nan)
        for k, points in enumerate(ANCHORS):
            features[lead + k * (ROWS_PER_GAP + 1)] = anchor_features(
                k, [vertices[vid(*p)] for p in points])
        frame["contact_depth"] = features[:, 1]
        for j, name in ((0, "contact_area"), (2, "contact_location_x"),
                        (3, "contact_location_y"), (4, "contact_location_z"),
                        (5, "contact_depth_along_normal")):
            frame[name] = features[:, j]
    stem = f"{session}_semicontrolled_block-order-{block}"
    csv = directory / f"{stem}_merged_data_pca-xyz.csv"
    frame.to_csv(csv, index=False)

    f = np.array([r[0] for r in records], np.int32)
    v = np.array([r[1] for r in records], np.int32)
    # Measured positions are not exactly the vertices (as on real data).
    xyz = (vertices[v.astype(np.int64)] + (0.0 if exact_grid else 0.01)).astype(np.float32)
    table = pd.DataFrame({"frame_index": f, "time_s": f / 30.0, "x": xyz[:, 0], "y": xyz[:, 1],
                          "z": xyz[:, 2], "signed_depth_mm": np.array([r[2] for r in records]),
                          "vertex_id": v})
    meta = {"schema_version": "2", "coordinate_space": "pca_calibrated", "units": "mm",
            "sign_convention": "negative_is_penetrating",
            "produced_by": "compute_somatosensory_characteristics",
            "pipeline_stage": "postprocessing", "reference_ply": ply.name,
            "reference_ply_vertex_count": str(len(vertices)), "dedup_epsilon": "0.5",
            **(meta_overrides or {})}
    parquet = depth_field_path_for_csv(csv)
    arrow = pa.Table.from_pandas(table, preserve_index=False)
    pq.write_table(arrow.replace_schema_metadata(meta), parquet)
    return csv, parquet, ply, vertices


def anchor_features(k: int, coords) -> np.ndarray:
    """30 Hz (area, depth, x, y, z, depth along normal) of anchor ``k``: as on real data, area and depth 0
    and no location without contact; awkward floats otherwise (bitwise checks)."""
    if not len(coords):
        return np.array([0.0, 0.0, np.nan, np.nan, np.nan, 0.0])
    return np.r_[1.1 * len(coords) + k / 3.0, 0.5 + k / 7.0, np.mean(coords, axis=0), 0.7 + k / 9.0]


def _surface(vertices):
    return build_surface_model(vertices, k=PARAMS.k_neighbours,
                               max_cached_sources=PARAMS.geodesic_cache_sources)


def _outputs(csv: Path, parquet: Path, out_dir: Path) -> BlockStageOutputs:
    out_csv = out_dir / csv.name
    return BlockStageOutputs(csv=out_csv, depth_field=out_dir / parquet.name,
                             interpolated_depth_field=interpolated_depth_field_path_for_csv(out_csv),
                             report=out_dir / f"{csv.stem}_interpolation_report.json")


def run_stage(tmp_path: Path, **block_kwargs):
    csv, parquet, ply, vertices = build_block(tmp_path / "blocks_rf_centered", **block_kwargs)
    outputs = _outputs(csv, parquet, tmp_path / "blocks_contact_interpolated")
    counts = interpolate_block_on_forearm(csv, parquet, ply, _surface(vertices), PARAMS, outputs,
                                          session="S", block="block-order-01")
    return csv, parquet, ply, vertices, outputs, counts


def review_cells(csv: Path, parquet: Path, ply: Path, vertices, out_dir: Path) -> pd.DataFrame:
    """The review harness's interpolated CSV for the same block."""
    from postprocessing.contact_interpolation.review_tasks import interpolate_block_contacts

    out = out_dir / "review.csv"
    interpolate_block_contacts(csv, parquet, ply, _surface(vertices), PARAMS, out,
                               out_dir / "review.json", session="S", block="block-order-01")
    return out


# ------------------------------------------------------------- stage outputs

def test_stage_csv_is_the_input_plus_the_flag_and_touch_columns(tmp_path):
    csv, _, _, _, outputs, counts = run_stage(tmp_path)
    source_lines = csv.read_bytes().decode("utf-8").splitlines(keepends=True)
    out_lines = outputs.csv.read_bytes().decode("utf-8").splitlines(keepends=True)
    assert len(out_lines) == len(source_lines)
    for src, out in zip(source_lines, out_lines):
        body = src.rstrip("\r\n")
        assert out.startswith(body + ",")  # every input byte kept
        added = out[len(body) + 1:].rstrip("\r\n")
        if src is source_lines[0]:
            assert added == ",".join(["contact_points_is_interpolated", "in_valid_touch",
                                      *FEATURE_1KHZ_COLUMNS])
        else:
            flag, touch, *features = added.split(",")
            assert flag in ("True", "False") and touch.isdigit() and len(features) == len(FEATURE_1KHZ_COLUMNS)
        assert out.endswith(src[len(body):])  # same terminator

    written = pd.read_csv(outputs.csv, dtype={"contact_points": object})
    original = pd.read_csv(csv, dtype={"contact_points": object})
    assert list(written.columns) == list(original.columns) + [
        "contact_points_is_interpolated", "in_valid_touch", *FEATURE_1KHZ_COLUMNS]
    assert written["contact_points_is_interpolated"].dtype == bool
    assert written["in_valid_touch"].dtype == np.int64
    pd.testing.assert_series_equal(written["contact_points"], original["contact_points"])
    assert int(written["contact_points_is_interpolated"].sum()) == counts.rows_interpolated == 165
    # Anchors are never flagged.
    assert not written.loc[original["frame_index"].notna(), "contact_points_is_interpolated"].any()


# ------------------------------------- 1 kHz contact features (contact-features-1khz)

def _feature_text(csv: Path, columns) -> pd.DataFrame:
    """The cells of ``columns`` as written (``""`` = empty)."""
    return pd.read_csv(csv, usecols=list(columns), dtype=str, na_filter=False)[list(columns)]


def _expected_1khz(csv: Path, out_csv: Path) -> np.ndarray:
    """Closed form, from the input CSV and the output flags: anchor values in the
    nerve span copied, ``(1 - t) * a + t * b`` on flagged rows, NaN elsewhere."""
    frame = pd.read_csv(csv, float_precision="round_trip")
    out = pd.read_csv(out_csv)
    values = frame[list(FEATURE_SOURCE_COLUMNS)].to_numpy(np.float64)
    anchors = np.flatnonzero(frame["frame_index"].notna().to_numpy()
                             & frame["time_nerve"].notna().to_numpy())
    expected = np.full(values.shape, np.nan)
    expected[anchors] = values[anchors]
    for row in np.flatnonzero(out["contact_points_is_interpolated"].to_numpy()):
        r0 = anchors[anchors < row].max()
        r1 = anchors[anchors > row].min()
        t = (row - r0) / (r1 - r0)
        expected[row] = (1.0 - t) * values[r0] + t * values[r1]
    return expected


@pytest.mark.parametrize("block_kwargs", [{}, {"nan_tail_rows": 40}])
def test_stage_writes_the_1khz_contact_features(tmp_path, block_kwargs):
    csv, _, _, _, outputs, counts = run_stage(tmp_path, **block_kwargs)
    written = pd.read_csv(outputs.csv, float_precision="round_trip")
    got = written[list(FEATURE_1KHZ_COLUMNS)].to_numpy(np.float64)
    expected = _expected_1khz(csv, outputs.csv)
    np.testing.assert_array_equal(got, expected)  # exact, NaN in the same places
    flags = written["contact_points_is_interpolated"].to_numpy()
    assert flags.sum() == counts.rows_interpolated > 0
    # Defined off the anchors exactly on the flagged rows, for every column.
    anchor = written["frame_index"].notna().to_numpy()
    for j in range(len(FEATURE_1KHZ_COLUMNS)):
        np.testing.assert_array_equal(np.isfinite(got[:, j]) & ~anchor, flags)
    # Anchors inside the nerve span: the input text, copied.
    text_in = _feature_text(csv, FEATURE_SOURCE_COLUMNS).to_numpy()
    text_out = _feature_text(outputs.csv, FEATURE_1KHZ_COLUMNS).to_numpy()
    in_span = anchor & written["time_nerve"].notna().to_numpy()
    np.testing.assert_array_equal(text_out[in_span], text_in[in_span])
    # Anchors outside the nerve span (nan_tail_rows) and every other row: empty.
    assert (text_out[~in_span & ~flags] == "").all()
    if block_kwargs:
        assert (anchor & ~in_span).sum() == 2
    # The 30 Hz columns are untouched.
    np.testing.assert_array_equal(text_in, _feature_text(outputs.csv, FEATURE_SOURCE_COLUMNS))


def test_stage_csv_prefix_is_the_input_plus_the_two_stage_columns(tmp_path):
    """Stripping the feature fields leaves the input line + the two stage fields."""
    csv, _, _, _, outputs, _ = run_stage(tmp_path)
    for src, out in zip(csv.read_bytes().decode("utf-8").splitlines(),
                        outputs.csv.read_bytes().decode("utf-8").splitlines()):
        stripped = out.rsplit(",", len(FEATURE_1KHZ_COLUMNS))[0]
        assert stripped.rsplit(",", 2)[0] == src


def test_touch_boundary_gaps_get_no_1khz_features(tmp_path):
    csv, outputs, counts = _scoped_run(tmp_path, "within_touch")
    written = pd.read_csv(outputs.csv, float_precision="round_trip")
    np.testing.assert_array_equal(written[list(FEATURE_1KHZ_COLUMNS)].to_numpy(np.float64),
                                  _expected_1khz(csv, outputs.csv))
    frame, rows, labels = _anchor_labels(csv)
    boundary = [k for k in range(len(rows) - 1) if labels[k] != labels[k + 1]]
    assert boundary and counts.touch_boundary > 0
    for k in boundary:
        assert written.loc[rows[k] + 1:rows[k + 1] - 1, list(FEATURE_1KHZ_COLUMNS)].isna().all().all()


def test_empty_depth_along_normal_stays_empty_across_its_gaps(tmp_path):
    # A contact frame whose lines all have no value: never filled, and it must not stop
    # the block. Anchor 3 bounds two filled gaps (frames 22-23-24).
    csv, parquet, ply, vertices = build_block(tmp_path / "in")
    anchors = np.flatnonzero(pd.read_csv(csv)["frame_index"].notna().to_numpy())
    anchor = int(anchors[3])
    _rewrite_cell(csv, anchor, "contact_depth_along_normal", np.nan)
    outputs = _outputs(csv, parquet, tmp_path / "out")
    interpolate_block_on_forearm(csv, parquet, ply, _surface(vertices), PARAMS, outputs,
                                 session="S", block="block-order-01")
    written = pd.read_csv(outputs.csv, usecols=["contact_points_is_interpolated",
                                                "contact_depth_along_normal_1khz", "contact_depth_1khz"])
    new_depth = written["contact_depth_along_normal_1khz"]
    flagged = written["contact_points_is_interpolated"].to_numpy().astype(bool)
    assert flagged[anchor - 1] and flagged[anchor + 1]
    assert np.isnan(new_depth.iloc[anchor - 1]) and np.isnan(new_depth.iloc[anchor])
    assert np.isnan(new_depth.iloc[anchor + 1])
    assert np.isfinite(written["contact_depth_1khz"].to_numpy()[flagged]).all()
    assert new_depth.to_numpy()[flagged].size > int(np.isnan(new_depth.to_numpy()[flagged]).sum()) > 0
    rows = json.loads(outputs.report.read_text())["contact_features_1khz"]["rows"]
    entry = rows["contact_depth_along_normal_1khz"]
    assert entry["anchor_nan"] >= 1
    assert entry["filled"] == int(np.isfinite(new_depth.to_numpy()[flagged]).sum())


def test_report_counts_the_1khz_contact_feature_rows(tmp_path):
    _, _, _, _, outputs, counts = run_stage(tmp_path, nan_tail_rows=40)
    report = json.loads(outputs.report.read_text())
    section = report["contact_features_1khz"]
    assert section["source_columns"] == list(FEATURE_SOURCE_COLUMNS)
    assert section["columns"] == list(FEATURE_1KHZ_COLUMNS)
    written = pd.read_csv(outputs.csv)
    in_span = (written["frame_index"].notna() & written["time_nerve"].notna()).to_numpy()
    for name in FEATURE_1KHZ_COLUMNS:
        entry = section["rows"][name]
        assert entry["filled"] == counts.rows_interpolated
        assert entry["anchor"] + entry["anchor_nan"] == in_span.sum() == 8
        assert entry["nan"] == int(written[name].isna().sum())
        assert entry["anchor"] + entry["filled"] + entry["nan"] == len(written)
    # Two anchors in the span have no contact, hence no location.
    assert section["rows"]["contact_location_x_1khz"]["anchor_nan"] == 2
    assert section["rows"]["contact_area_1khz"]["anchor_nan"] == 0


def _rewrite_cell(csv: Path, row: int, column: str, value) -> None:
    frame = pd.read_csv(csv, dtype={"contact_points": object})
    frame.loc[row, column] = value
    frame.to_csv(csv, index=False)


@pytest.mark.parametrize("change, error, match", [
    ("missing_column", KeyError, "contact_area"),
    ("off_anchor_value", ValueError, "not a Kinect-frame row"),
    ("already_has_1khz", ValueError, "contact_depth_1khz"),
    ("nan_anchor_in_gap", ValueError, "1 kHz contact features: gap .* an anchor value is NaN"),
])
def test_stage_raises_on_invalid_feature_columns(tmp_path, change, error, match):
    csv, parquet, ply, vertices = build_block(tmp_path / "in")
    anchors = np.flatnonzero(pd.read_csv(csv)["frame_index"].notna().to_numpy())
    if change == "missing_column":
        pd.read_csv(csv, dtype={"contact_points": object}).drop(
            columns="contact_area").to_csv(csv, index=False)
    elif change == "off_anchor_value":
        _rewrite_cell(csv, int(anchors[3]) + 1, "contact_location_y", 1.5)
    elif change == "already_has_1khz":
        frame = pd.read_csv(csv, dtype={"contact_points": object})
        frame["contact_depth_1khz"] = np.nan
        frame.to_csv(csv, index=False)
    else:  # anchor 3 bounds two filled gaps (frames 22-23-24)
        _rewrite_cell(csv, int(anchors[3]), "contact_location_z", np.nan)
    outputs = _outputs(csv, parquet, tmp_path / "out")
    with pytest.raises(error, match=match):
        interpolate_block_on_forearm(csv, parquet, ply, _surface(vertices), PARAMS, outputs,
                                     session="S", block="block-order-01")
    assert not outputs.csv.exists()


def test_driver_refuses_up_to_date_outputs_without_the_1khz_columns(tmp_path):
    driver = _driver()
    csv, parquet, ply, _ = build_block(tmp_path / "blocks_rf_centered")
    out_dir = tmp_path / "blocks_contact_interpolated"
    run = dict(session_id="S", interpolation_options=_options())
    (out_csv,), _ = driver.interpolate_contacts_on_forearm([csv], ply, out_dir, **run,
                                                            force_processing=False)
    # An output of the previous stage version: the same CSV without the 5 columns.
    lines = out_csv.read_bytes().decode("utf-8").splitlines(keepends=True)
    old = [line.rstrip("\r\n").rsplit(",", 5)[0] + line[len(line.rstrip("\r\n")):]
           for line in lines]
    stamp = out_csv.stat().st_mtime_ns
    out_csv.write_bytes("".join(old).encode("utf-8"))
    os.utime(out_csv, ns=(stamp, stamp))
    with pytest.raises(RuntimeError, match="force_processing"):
        driver.interpolate_contacts_on_forearm([csv], ply, out_dir, **run,
                                               force_processing=False)
    driver.interpolate_contacts_on_forearm([csv], ply, out_dir, **run, force_processing=True)
    header = out_csv.read_text(encoding="utf-8").splitlines()[0].split(",")
    assert header[-len(FEATURE_1KHZ_COLUMNS):] == list(FEATURE_1KHZ_COLUMNS)
    driver.interpolate_contacts_on_forearm([csv], ply, out_dir, **run,
                                           force_processing=False)  # current: skipped quietly


def test_stage_copies_the_measured_sidecar_byte_for_byte(tmp_path):
    _, parquet, _, _, outputs, _ = run_stage(tmp_path)
    assert outputs.depth_field.name == parquet.name
    assert outputs.depth_field.read_bytes() == parquet.read_bytes()
    # The new folder keeps the CSV <-> sidecar pairing.
    assert depth_field_path_for_csv(outputs.csv) == outputs.depth_field


def test_interpolated_depth_field_name():
    csv = Path("x/S_semicontrolled_block-order-01_merged_data_pca-xyz.csv")
    assert interpolated_depth_field_path_for_csv(csv).name == (
        "S_semicontrolled_block-order-01_contact_depth_field_interpolated_pca-xyz.parquet")
    with pytest.raises(ValueError):
        interpolated_depth_field_path_for_csv(Path("x/unrelated.csv"))


def test_interpolated_depth_field_schema_and_metadata(tmp_path):
    csv, parquet, _, vertices, outputs, counts = run_stage(tmp_path)
    table, meta = read_block_depth_field(outputs.interpolated_depth_field)
    assert list(table.columns) == ["row", "time_nerve", "x", "y", "z", "signed_depth_mm",
                                   "vertex_id", "is_measured", "touch_id"]
    assert [str(t) for t in table.dtypes] == ["int32", "float64", "float32", "float32", "float32",
                                              "float64", "int32", "bool", "int32"]
    assert meta["schema"] == "contact_depth_field_interpolated" and meta["schema_version"] == "3"
    assert meta["source_schema_version"] == "2"
    source_meta = {k.decode(): v.decode() for k, v in pq.read_schema(parquet).metadata.items()}
    for key in ("coordinate_space", "reference_ply", "reference_ply_vertex_count",
                "dedup_epsilon", "units", "sign_convention", "pipeline_stage"):
        assert meta[key] == source_meta[key]  # carried, not restamped
    assert meta["coordinate_space"] == "pca_calibrated"
    assert json.loads(meta["gap_counts"]) == counts.as_dict()
    assert "empty_share_single_vertex" in json.loads(meta["gap_counts"])
    assert "no_nerve_time_rows" in json.loads(meta["gap_counts"])
    assert meta["contact_mode"] == "single" and meta["source_commit"] == "e4c2649"
    assert meta["merged_csv"] == csv.name
    assert meta["param_k_neighbours"] == "8" and meta["param_contact_mode"] == "auto"
    times = pd.read_csv(csv)["time_nerve"].to_numpy()
    np.testing.assert_array_equal(table["time_nerve"].to_numpy(), times[table["row"].to_numpy()])
    report = json.loads(outputs.report.read_text())
    assert report["gap_counts"] == counts.as_dict() and report["source_commit"] == "e4c2649"


def _rewrite_metadata(path: Path, **changes):
    arrow = pq.read_table(path)
    meta = {**{k.decode(): v.decode() for k, v in arrow.schema.metadata.items()}, **changes}
    pq.write_table(arrow.replace_schema_metadata(meta), path)


@pytest.mark.parametrize("changes, message", [
    ({"schema_version": "5"}, "schema_version"),
    ({"schema_version": "2"}, "outdated.*Recompute"),
    ({"schema_version": "1"}, "schema_version"),
    ({"schema": "contact_depth_field"}, "schema"),
    ({"coordinate_space": "kinect_native"}, "coordinate_space"),
    ({"units": "m"}, "units"),
    ({"contact_mode": "both"}, "contact_mode"),
])
def test_interpolated_depth_field_reader_raises_on_unknown_values(tmp_path, changes, message):
    _, _, _, _, outputs, _ = run_stage(tmp_path)
    _rewrite_metadata(outputs.interpolated_depth_field, **changes)
    with pytest.raises(ValueError, match=message):
        read_block_depth_field(outputs.interpolated_depth_field)


def test_interpolated_depth_field_reader_raises_on_a_wrong_dtype(tmp_path):
    _, _, _, _, outputs, _ = run_stage(tmp_path)
    arrow = pq.read_table(outputs.interpolated_depth_field)
    arrow = arrow.set_column(0, "row", arrow.column("row").cast(pa.int64()))
    pq.write_table(arrow, outputs.interpolated_depth_field)
    with pytest.raises(ValueError, match="dtype"):
        read_block_depth_field(outputs.interpolated_depth_field)


def test_measured_rows_are_the_sidecar_rows_verbatim_with_duplicates(tmp_path):
    csv, parquet, _, _, outputs, _ = run_stage(tmp_path)
    table, _ = read_block_depth_field(outputs.interpolated_depth_field)
    measured = table[table["is_measured"]].reset_index(drop=True)
    source = pq.read_table(parquet).to_pandas()
    frame = pd.read_csv(csv)
    row_of_frame = {int(f): r for r, f in zip(np.flatnonzero(frame["frame_index"].notna()),
                                              frame["frame_index"].dropna())}
    assert len(measured) == len(source)
    np.testing.assert_array_equal(measured["row"], [row_of_frame[f] for f in source["frame_index"]])
    for column in ("x", "y", "z", "signed_depth_mm", "vertex_id"):
        np.testing.assert_array_equal(measured[column].to_numpy(), source[column].to_numpy())
    # The duplicate point of frame 22 is kept as two rows.
    dup = measured[measured["row"] == row_of_frame[22]]
    assert len(dup) == 2 and dup["vertex_id"].nunique() == 1


def test_parquet_and_csv_describe_the_same_contacts(tmp_path):
    """Per row: flagged rows = filled rows; vertex sets = the review harness's cells."""
    from postprocessing.contact_interpolation import parse_contact_point_cells

    csv, parquet, ply, vertices, outputs, _ = run_stage(tmp_path)
    table, _ = read_block_depth_field(outputs.interpolated_depth_field)
    flags = pd.read_csv(outputs.csv)["contact_points_is_interpolated"].to_numpy()
    filled = table[~table["is_measured"]]
    np.testing.assert_array_equal(np.flatnonzero(flags), np.unique(filled["row"]))
    assert not filled.duplicated(["row", "vertex_id"]).any()  # unique (row, vertex)

    review = pd.read_csv(review_cells(csv, parquet, ply, vertices, tmp_path))
    for row, group in filled.groupby("row"):
        cell = review.loc[row, "contact_points_interpolated"]
        coords, _ = parse_contact_point_cells([cell], [f"row {row}"])
        expected = np.round(vertices[group["vertex_id"].to_numpy()], 1)
        assert sorted(map(tuple, coords)) == sorted(map(tuple, expected))
        depths = np.array(review.loc[row, "contact_depths_interpolated"].strip("[]").split(),
                          dtype=np.float64)
        np.testing.assert_array_equal(depths, group["signed_depth_mm"].to_numpy())
        # Filled positions are the vertices themselves.
        np.testing.assert_array_equal(
            group[["x", "y", "z"]].to_numpy(),
            vertices[group["vertex_id"].to_numpy()].astype(np.float32))
    measured = table[table["is_measured"]]
    counts = measured.groupby("row").size()
    for row, n in counts.items():
        cell = pd.read_csv(csv).loc[row, "contact_points"]
        assert n == len(parse_contact_point_cells([cell], ["r"])[0])


@pytest.mark.parametrize("kwargs, key", [({}, "default"), ({"nan_tail_rows": 40}, "nan_tail_40")])
def test_review_outputs_are_byte_identical_after_the_refactor(tmp_path, kwargs, key):
    csv, parquet, ply, vertices = build_block(tmp_path / "blocks_rf_centered",
                                              feature_columns=False, **kwargs)
    out = review_cells(csv, parquet, ply, vertices, tmp_path)
    assert hashlib.sha256(out.read_bytes()).hexdigest() == REVIEW_CSV_SHA256[key]


def test_rows_outside_the_nerve_span_are_not_emitted(tmp_path):
    csv, _, _, _, outputs, counts = run_stage(tmp_path, nan_tail_rows=40)
    frame = pd.read_csv(csv)
    first_nan = int(np.flatnonzero(frame["time_nerve"].isna())[0])
    table, meta = read_block_depth_field(outputs.interpolated_depth_field)
    assert table["row"].max() < first_nan
    assert (counts.no_nerve_time_rows, counts.no_nerve_time_anchors) == (40, 2)
    assert json.loads(meta["gap_counts"])["no_nerve_time_rows"] == 40
    flags = pd.read_csv(outputs.csv)["contact_points_is_interpolated"]
    assert not flags.iloc[first_nan:].any()


# ---------------------------------------------------------------- zero head

def test_zero_head_counts_as_no_nerve_time():
    times = np.r_[np.zeros(5), 2.6e-05 + np.arange(10) / 1000.0]
    assert nerve_recorded_span(times, "b") == (5, 15)
    rows, frames = np.array([2, 7, 12]), np.array([1, 2, 3])
    span = clip_anchors_to_nerve_span(times, rows, frames, "b")
    assert span.rows.tolist() == [7, 12] and span.excluded_frames.tolist() == [1]
    assert (span.no_nerve_time_rows, span.no_nerve_time_anchors) == (5, 1)


def test_zero_head_after_a_nan_head_and_with_a_nan_tail():
    times = np.r_[np.full(2, np.nan), np.zeros(3), 1.0 + np.arange(4), np.full(3, np.nan)]
    assert nerve_recorded_span(times, "b") == (5, 9)


def test_a_single_leading_zero_is_an_ordinary_first_sample():
    times = np.arange(10) / 1000.0  # starts at exactly 0.0
    assert nerve_recorded_span(times, "b") == (0, 10)


@pytest.mark.parametrize("times, match", [
    (np.r_[0.5, 0.6, 0.0, 0.0, 0.7, 0.8], "zero run"),              # zeros mid-block
    (np.r_[0.5, 0.6, 0.7, 0.0, 0.0], "zero run"),                   # zeros at the tail
    (np.r_[0.0, 0.0, 0.3, 0.2, 0.4], "strictly increasing"),        # head, then not increasing
    (np.r_[0.0, 0.0, -0.1, 0.1], "strictly increasing"),            # head, then negative
    (np.zeros(4), "0.0"),                                           # nothing but zeros
])
def test_zero_run_elsewhere_raises(times, match):
    with pytest.raises(ValueError, match=match):
        nerve_recorded_span(times, "b")


def test_stage_on_a_zero_head_block(tmp_path):
    # Anchors at rows 3 (frame 20, no contact), 37 (frame 21), 71 (frame 22), ...
    _, _, _, _, outputs, counts = run_stage(tmp_path / "short", zero_head=3)
    assert (counts.no_nerve_time_rows, counts.no_nerve_time_anchors) == (3, 0)
    _, _, _, _, head_outputs, head = run_stage(tmp_path / "long", zero_head=40)
    # The head covers the anchors of frames 20 and 21: the gap 21 -> 22 is no
    # longer formed and frame 21's measured rows are not emitted.
    assert (head.no_nerve_time_rows, head.no_nerve_time_anchors) == (40, 2)
    assert head.interpolated == counts.interpolated - 1
    assert head.onset == counts.onset - 1  # the onset gap 20 -> 21 went with them
    table, meta = read_block_depth_field(head_outputs.interpolated_depth_field)
    assert table["row"].min() == 71 and (table["time_nerve"] > 0).all()
    assert json.loads(meta["gap_counts"])["no_nerve_time_anchors"] == 2
    flags = pd.read_csv(head_outputs.csv)["contact_points_is_interpolated"]
    assert not flags.iloc[:71].any()


# ------------------------------------------------------------- stage driver

def _driver():
    return _load_module("_5_postprocessing_interpolate_contacts_on_forearm",
                        SCRIPTS_DIR / "_5_postprocessing" / "interpolate_contacts_on_forearm.py")


def _options(**changes):
    return {**{"k_neighbours": 8, "cluster_eps_mm": 4.0, "min_cluster_size": 3,
               "contact_mode": "auto", "precision_decimals": 1,
               "max_surface_distance_mm": 15.0, "geodesic_cache_sources": 50,
               "touch_scope": "within_touch"}, **changes}


def test_driver_writes_all_outputs_and_is_idempotent(tmp_path):
    driver = _driver()
    csv, parquet, ply, _ = build_block(tmp_path / "blocks_rf_centered")
    out_dir = tmp_path / "blocks_contact_interpolated"
    csvs, parquets = driver.interpolate_contacts_on_forearm(
        [csv], ply, out_dir, session_id="S", interpolation_options=_options(),
        force_processing=False)
    assert csvs == [out_dir / csv.name]
    assert parquets == [interpolated_depth_field_path_for_csv(out_dir / csv.name)]
    expected = {csv.name, parquet.name, parquets[0].name,
                f"{csv.stem}_interpolation_report.json"}
    assert {p.name for p in out_dir.iterdir()} == expected
    stamp = parquets[0].stat().st_mtime_ns
    driver.interpolate_contacts_on_forearm([csv], ply, out_dir, session_id="S",
                                           interpolation_options=_options(),
                                           force_processing=False)
    assert parquets[0].stat().st_mtime_ns == stamp  # up to date: not rewritten


@pytest.mark.parametrize("options, error", [
    (_options(k_neighbours=None), KeyError),
    ({k: v for k, v in _options().items() if k != "contact_mode"}, KeyError),
    (_options(extra=1), KeyError),
    (_options(k_neighbours=True), TypeError),
    (_options(cluster_eps_mm="4"), TypeError),
    (_options(contact_mode="both"), ValueError),
    ({k: v for k, v in _options().items() if k != "touch_scope"}, KeyError),
    (_options(touch_scope=None), KeyError),
    (_options(touch_scope="touch"), ValueError),
    (_options(max_surface_distance_mm=0.0), ValueError),
])
def test_driver_rejects_invalid_options(tmp_path, options, error):
    csv, _, ply, _ = build_block(tmp_path / "blocks_rf_centered")
    with pytest.raises(error):
        _driver().interpolate_contacts_on_forearm([csv], ply, tmp_path / "out", session_id="S",
                                                  interpolation_options=options,
                                                  force_processing=False)


def test_driver_raises_on_no_block_and_missing_inputs(tmp_path):
    driver = _driver()
    csv, parquet, ply, _ = build_block(tmp_path / "blocks_rf_centered")
    with pytest.raises(ValueError, match="no block CSV"):
        driver.interpolate_contacts_on_forearm([], ply, tmp_path / "out", session_id="S",
                                               interpolation_options=_options(),
                                               force_processing=False)
    parquet.unlink()
    with pytest.raises(FileNotFoundError):
        driver.interpolate_contacts_on_forearm([csv], ply, tmp_path / "out", session_id="S",
                                               interpolation_options=_options(),
                                               force_processing=False)


def test_shipped_options_match_the_review_options():
    from ruamel.yaml import YAML

    yaml = YAML(typ="rt")
    stage = dict(yaml.load(WORKFLOW_YAML.read_text(encoding="utf-8"))["tasks"]
                 ["interpolate_contacts_on_forearm"]["options"])
    review = dict(yaml.load(REVIEW_YAML.read_text(encoding="utf-8"))["tasks"]
                  ["interpolate_contacts"]["options"])
    assert stage.pop("force_processing") is False
    review.pop("force_processing")
    assert stage == review
    InterpolationParams.from_options(stage, "shipped")  # every option present and valid


# ---------------------------------------------------------- aggregate_session

def _aggregate_module():
    return _load_module("_4_merging_aggregate_blocks_session",
                        SCRIPTS_DIR / "_4_merging" / "aggregate_blocks_session.py")


def _two_block_session(tmp_path: Path):
    driver = _driver()
    blocks_dir = tmp_path / "blocks_rf_centered"
    inputs = [build_block(blocks_dir, block=b)[:3] for b in ("01", "04")]
    ply = inputs[0][2]
    csvs, parquets = driver.interpolate_contacts_on_forearm(
        [i[0] for i in inputs], ply, tmp_path / "blocks_contact_interpolated", session_id="S",
        interpolation_options=_options(), force_processing=False)
    return csvs, parquets, ply


def test_aggregate_session_concatenates_csvs_and_depth_fields(tmp_path):
    aggregate = _aggregate_module()
    csvs, parquets, ply = _two_block_session(tmp_path)
    out_csv = tmp_path / "S_semicontrolled_aggregated_session.csv"
    out_parquet = tmp_path / "S_semicontrolled_aggregated_contact_depth_field_interpolated.parquet"
    aggregate.aggregate_session_blocks(csvs, out_csv, input_parquets=parquets,
                                       aggregated_parquet_path=out_parquet, forearm_ply_path=ply)
    merged = pd.read_csv(out_csv, dtype={"block_order_id": str})
    blocks = [pd.read_csv(p) for p in csvs]
    assert len(merged) == sum(len(b) for b in blocks)
    assert merged["block_order_id"].tolist() == ["01"] * len(blocks[0]) + ["04"] * len(blocks[1])
    assert set(merged["source_block_file"]) == {p.name for p in csvs}
    assert "contact_points_is_interpolated" in merged.columns
    # The 1 kHz contact features flow through (plan contact-features-1khz): the
    # aggregated values are the block values (aggregate_session parses the
    # blocks with pandas' default parser and writes repr, read back exactly).
    exact = pd.read_csv(out_csv, float_precision="round_trip", usecols=list(FEATURE_1KHZ_COLUMNS))
    by_default = pd.concat([pd.read_csv(p, usecols=list(FEATURE_1KHZ_COLUMNS)) for p in csvs],
                           ignore_index=True)
    assert list(exact.columns) == list(FEATURE_1KHZ_COLUMNS)
    assert exact.notna().any().all()
    pd.testing.assert_frame_equal(exact, by_default, check_exact=True)

    table, meta = read_session_depth_field(out_parquet)
    per_block = [read_block_depth_field(p)[0] for p in parquets]
    assert len(table) == sum(len(t) for t in per_block)
    assert table["block_order_id"].tolist() == ["01"] * len(per_block[0]) + ["04"] * len(per_block[1])
    assert set(table["source_block_file"]) == {p.name for p in parquets}
    np.testing.assert_array_equal(table.loc[table["block_order_id"] == "04", "row"].to_numpy(),
                                  per_block[1]["row"].to_numpy())  # row kept per block
    listed = json.loads(meta["blocks"])
    assert [b["block_order_id"] for b in listed] == ["01", "04"]
    assert all("gap_counts" in b and b["n_rows"] > 0 for b in listed)
    assert meta["coordinate_space"] == "pca_calibrated"
    assert (tmp_path / "S_forearm.ply").read_bytes() == ply.read_bytes()

    stamp = out_parquet.stat().st_mtime_ns
    aggregate.aggregate_session_blocks(csvs, out_csv, input_parquets=parquets,
                                       aggregated_parquet_path=out_parquet, forearm_ply_path=ply)
    assert out_parquet.stat().st_mtime_ns == stamp  # up to date, PLY copy included


def test_aggregate_session_raises_instead_of_skipping(tmp_path):
    aggregate = _aggregate_module()
    csvs, parquets, ply = _two_block_session(tmp_path)
    out_csv = tmp_path / "S_semicontrolled_aggregated_session.csv"
    out_parquet = tmp_path / "S_agg.parquet"

    def run(inputs=csvs, sidecars=parquets, forearm=ply, force=True):
        aggregate.aggregate_session_blocks(inputs, out_csv, input_parquets=sidecars,
                                           aggregated_parquet_path=out_parquet,
                                           forearm_ply_path=forearm, force_processing=force)

    with pytest.raises(ValueError, match="no block CSV"):
        run(inputs=[], sidecars=[])
    with pytest.raises(FileNotFoundError, match="forearm PLY"):
        run(forearm=tmp_path / "missing.ply")
    renamed = csvs[1].with_name("S_semicontrolled_block_merged_data_pca-xyz.csv")
    csvs[1].rename(renamed)
    with pytest.raises(ValueError, match="block-order-NN"):
        run(inputs=[csvs[0], renamed])
    renamed.rename(csvs[1])
    csvs[1].write_bytes(b"\xff\xfe\x00 not a csv \x00")
    with pytest.raises(RuntimeError, match="failed to read block"):
        run()


# ----------------------------------------------------------------- workflow

def _stage_names_in_script() -> list:
    tree = ast.parse(WORKFLOW_SCRIPT.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "pipeline_stages" for t in node.targets):
            names = []
            for element in node.value.elts:
                for key, value in zip(element.keys, element.values):
                    if isinstance(key, ast.Constant) and key.value == "name":
                        names.append(value.value)
            return names
    raise AssertionError("pipeline_stages not found")


def test_stage_order_matches_the_dag_yaml():
    from ruamel.yaml import YAML

    tasks = YAML(typ="rt").load(WORKFLOW_YAML.read_text(encoding="utf-8"))["tasks"]
    script = _stage_names_in_script()
    assert script == list(tasks)
    i = script.index("interpolate_contacts_on_forearm")
    assert script[i - 1] == "center_on_receptive_field" and script[i + 1] == "project_contact_edges"
    assert script[i + 2] == "aggregate_session"
    for previous, name in zip(script, script[1:]):  # a chain: each depends on the one before
        assert list(tasks[name]["depends_on"]) == [previous]


def test_stage_loop_never_continues_inside_the_executor():
    """Only the can_run check may skip a stage; a skip must never be marked completed."""
    tree = ast.parse(WORKFLOW_SCRIPT.read_text(encoding="utf-8"))
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                    and n.name == "run_single_session_postprocessing")
    withs = [n for n in ast.walk(function) if isinstance(n, ast.With)]
    assert len(withs) == 1
    continues = [n for n in ast.walk(withs[0]) if isinstance(n, ast.Continue)]
    assert len(continues) == 1  # `if not executor.can_run: continue`


_PROBE = r'''
import json, sys
import postprocess_workflow_kinect_auto as wf

out = {}
try:
    wf.require_nonempty_list_params("t", {"input_files": [], "input_parquets": None})
    out["guard"] = None
except ValueError as exc:
    out["guard"] = str(exc)
wf.require_nonempty_list_params("t", {"input_files": ["a"], "input_parquets": None})

class Handler:
    def __init__(self, path): pass
    def copy(self): return self
    def get_parameter(self, name, default=None): return default

class Config:
    def __init__(self, config_data, database_path):
        self.session_id = config_data
    def with_merged_root(self, root): return self

wf.DagConfigHandler = Handler
wf.KinectConfig = Config
wf.KinectConfigFileHandler.load_and_resolve_config = staticmethod(lambda f: f)
ran = []

def fake_session(session_id, session_configs, dag_handler, **kwargs):
    ran.append(session_id)
    if session_id == "A":
        return {"status": "failed", "error": "task X failed"}
    if session_id == "B":
        raise FileNotFoundError("missing CSV")
    return {"status": "success", "completed_tasks": []}

wf.run_single_session_postprocessing = fake_session
try:
    wf.run_batch_postprocessing(["A", "B", "C"], None, None, None, None, parallel=False)
    out["batch"] = None
except RuntimeError as exc:
    out["batch"] = str(exc)
out["ran"] = ran
sys.stdout.write("<<<JSON>>>" + json.dumps(out) + "<<<END>>>")
'''


def test_workflow_guard_raises_and_batch_reports_failures():
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(SRC_DIR), str(SCRIPTS_DIR)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    env["PYTHONIOENCODING"] = "utf-8"
    completed = subprocess.run([sys.executable, "-c", _PROBE], cwd=str(REPO_ROOT), env=env,
                               capture_output=True, text=True, encoding="utf-8",
                               errors="replace", timeout=600)
    if "<<<JSON>>>" not in (completed.stdout or ""):
        if "ModuleNotFoundError" in (completed.stderr or ""):
            pytest.skip(f"workflow script not importable here:\n{completed.stderr[-2000:]}")
        pytest.fail(f"probe failed\nstdout={completed.stdout}\nstderr={completed.stderr}")
    result = json.loads(completed.stdout.split("<<<JSON>>>", 1)[1].split("<<<END>>>", 1)[0])
    assert result["guard"] is not None and "input_files" in result["guard"]
    assert result["ran"] == ["A", "B", "C"]  # a failure does not stop the batch
    assert result["batch"] is not None and "2 of 3" in result["batch"]
    assert "'A'" in result["batch"] and "'B'" in result["batch"]


# ------------------------------------------- RF centring passthrough (Decision T)

def _rf_stage():
    pytest.importorskip("open3d")
    return _load_module("_5_postprocessing_center_on_receptive_field",
                        SCRIPTS_DIR / "_5_postprocessing" / "center_on_receptive_field.py")


def test_rf_passthrough_outputs_are_not_older_than_inputs(tmp_path, monkeypatch):
    """Decision T: the no-cluster passthrough must leave the session up to date.

    With ``copy2`` the copies kept the PCA stage's mtimes, older than the
    stage's newest input (the forearm PLY), so every later run re-ran the stage.
    """
    rf = _rf_stage()
    monkeypatch.setattr(rf, "_compute_rf_center", lambda files, config: (
        None, {"status": "no_cluster_found", "rf_center": None}))
    csv, parquet, ply, _ = build_block(tmp_path / "blocks_pca_calibrated")
    # As on real data: the CSV and sidecar predate the forearm PLY.
    base = 1_700_000_000
    os.utime(csv, (base, base))
    os.utime(parquet, (base + 1, base + 1))
    os.utime(ply, (base + 7, base + 7))
    inputs = [csv, parquet, ply]

    out_dir = tmp_path / "blocks_rf_centered"
    ply_out_dir = tmp_path / "forearm_rf_centered"
    origin = tmp_path / "rf_center_origin.json"
    csvs, parquets = rf.center_on_receptive_field(
        [csv], ply, out_dir, ply_out_dir, origin, force_processing=False)

    outputs = csvs + parquets + [ply_out_dir / ply.name, origin]
    newest_input = max(p.stat().st_mtime_ns for p in inputs)
    assert min(p.stat().st_mtime_ns for p in outputs) >= newest_input
    for src, dst in zip(inputs, outputs[:3]):
        assert src.read_bytes() == dst.read_bytes()  # still a byte copy
    assert json.loads(origin.read_text())["status"] == "no_cluster_found"

    stamps = [p.stat().st_mtime_ns for p in outputs]
    assert not rf.should_process_task(input_paths=inputs, output_paths=outputs)
    rf.center_on_receptive_field([csv], ply, out_dir, ply_out_dir, origin,
                                 force_processing=False)
    assert [p.stat().st_mtime_ns for p in outputs] == stamps  # up to date: not rewritten


# ------------------------------------------------ Decision U: bounded memory

def _morph_options(frame, parquet):
    from postprocessing.contact_interpolation import MeasuredDepths, load_depth_field

    depth_table, _ = load_depth_field(parquet)
    return dict(
        times=frame["time_nerve"].to_numpy(np.float64),
        touch_ids=frame["single_touch_id"].to_numpy(np.float64), touch_scope=PARAMS.touch_scope,
        column="contact_points",
        precision=PARAMS.precision_decimals, contact_mode=PARAMS.contact_mode,
        cluster_eps=PARAMS.cluster_eps_mm, min_cluster_size=PARAMS.min_cluster_size,
        max_surface_distance_mm=PARAMS.max_surface_distance_mm,
        measured_depths=MeasuredDepths(depth_table["frame_index"].to_numpy(np.int64),
                                       depth_table["vertex_id"].to_numpy(np.int64),
                                       depth_table["signed_depth_mm"].to_numpy(np.float64)),
        source="S block-order-01")


def _run_with_chunks(tmp_path: Path, chunk_rows: int, name: str, **block_kwargs):
    csv, parquet, ply, vertices = build_block(tmp_path / "blocks_rf_centered", **block_kwargs)
    outputs = _outputs(csv, parquet, tmp_path / name)
    interpolate_block_on_forearm(csv, parquet, ply, _surface(vertices), PARAMS, outputs,
                                 session="S", block="block-order-01", chunk_rows=chunk_rows)
    return csv, parquet, ply, vertices, outputs


@pytest.mark.parametrize("block_kwargs", [{}, {"zero_head": 5, "nan_tail_rows": 40}])
@pytest.mark.parametrize("chunk_rows", [1, 7, 40])
def test_chunked_stage_equals_the_whole_block_run(tmp_path, chunk_rows, block_kwargs):
    """Chunk size changes no output: tables, metadata, CSV and report agree."""
    *_, whole = _run_with_chunks(tmp_path, 10 ** 9, "whole", **block_kwargs)
    *_, chunked = _run_with_chunks(tmp_path, chunk_rows, "chunked", **block_kwargs)
    a = pq.read_table(chunked.interpolated_depth_field)
    b = pq.read_table(whole.interpolated_depth_field)
    assert a.num_rows > 0
    assert a.equals(b, check_metadata=True)
    assert chunked.csv.read_bytes() == whole.csv.read_bytes()
    volatile = {"created", "runtime_s", "outputs"}
    rep_a, rep_b = (json.loads(p.report.read_text()) for p in (chunked, whole))
    assert {k: v for k, v in rep_a.items() if k not in volatile} == \
        {k: v for k, v in rep_b.items() if k not in volatile}


def test_chunked_stage_equals_the_pre_streaming_whole_table_write(tmp_path):
    """The stage's streamed parquet equals the whole-table path it replaced."""
    from postprocessing.contact_interpolation import (
        interpolate_contact_morph, load_depth_field, write_block_depth_field)
    from postprocessing.contact_interpolation.interpolation_rules import (
        anchor_rows_from_frame_index, touch_id_per_row, touch_ids_at_anchors)
    from postprocessing.contact_interpolation.pipeline_stage import (
        build_interpolated_depth_table)

    csv, parquet, ply, vertices, chunked = _run_with_chunks(tmp_path, 5, "chunked")
    frame = pd.read_csv(csv, low_memory=False)
    rows, frames = anchor_rows_from_frame_index(frame["frame_index"], csv.name)
    surface = _surface(vertices)
    morph = interpolate_contact_morph(frame, rows, frames, surface,
                                      depth_output_column="contact_depths_interpolated",
                                      **_morph_options(frame, parquet))
    carried = morph.columns["contact_points_interpolated"].to_numpy(dtype=object)
    span = ~pd.isna(carried[rows])
    depth_table, _ = load_depth_field(parquet)
    touch = touch_id_per_row(len(frame), rows,
                             touch_ids_at_anchors(frame["single_touch_id"], rows, "S"))
    table = build_interpolated_depth_table(
        morph, depth_table, dict(zip(frames[span].tolist(), rows[span].tolist())),
        frame["time_nerve"].to_numpy(np.float64), touch, surface.vertices, "S")
    metadata = read_block_depth_field(chunked.interpolated_depth_field)[1]
    reference = tmp_path / "reference.parquet"
    write_block_depth_field(table, metadata, reference)
    assert pq.read_table(chunked.interpolated_depth_field).equals(
        pq.read_table(reference), check_metadata=True)


@pytest.mark.parametrize("chunk_rows", [1, 2, 3, 13, 10 ** 9])
def test_morph_chunks_split_neither_rows_nor_anchor_segments(tmp_path, chunk_rows):
    """Chunks concatenate to the whole morph table, no row duplicated or split."""
    from postprocessing.contact_interpolation import (
        interpolate_contact_morph, prepare_contact_morph)
    from postprocessing.contact_interpolation.interpolation_rules import (
        anchor_rows_from_frame_index)
    from postprocessing.contact_interpolation.pipeline_stage import iter_morph_chunks

    csv, parquet, _, vertices = build_block(tmp_path)
    frame = pd.read_csv(csv, low_memory=False)
    rows, frames = anchor_rows_from_frame_index(frame["frame_index"], csv.name)
    surface = _surface(vertices)
    whole = interpolate_contact_morph(frame, rows, frames, surface, depth_output_column="d",
                                      **_morph_options(frame, parquet)).table
    run = prepare_contact_morph(frame, rows, frames, surface, **_morph_options(frame, parquet))
    chunks = list(iter_morph_chunks(run.segments(), chunk_rows))
    run.finish()
    tables = [t for _, t in chunks]
    pd.testing.assert_frame_equal(pd.concat(tables, ignore_index=True), whole)
    anchors = np.concatenate([a for a, _ in chunks])
    np.testing.assert_array_equal(anchors, run.rows)  # every anchor once, in order
    for (anchor_rows, table), (next_anchors, next_table) in zip(chunks, chunks[1:]):
        assert anchor_rows[-1] < next_anchors[0]
        if len(table) and len(next_table):
            assert table["row"].iloc[-1] < next_table["row"].iloc[0]  # no row split
            assert next_table["row"].iloc[0] >= next_anchors[0]  # a chunk starts on its anchor
    if chunk_rows > 1:
        assert all(len(t) >= chunk_rows for t in tables[:-1])


def test_morph_run_counts_need_every_segment(tmp_path):
    from postprocessing.contact_interpolation import prepare_contact_morph
    from postprocessing.contact_interpolation.interpolation_rules import (
        anchor_rows_from_frame_index)

    csv, parquet, _, vertices = build_block(tmp_path)
    frame = pd.read_csv(csv, low_memory=False)
    rows, frames = anchor_rows_from_frame_index(frame["frame_index"], csv.name)
    run = prepare_contact_morph(frame, rows, frames, _surface(vertices),
                                **_morph_options(frame, parquet))
    segments = run.segments()
    next(segments)
    with pytest.raises(RuntimeError, match="consumed"):
        run.finish()
    list(segments)
    run.finish()
    with pytest.raises(RuntimeError, match="once"):
        next(run.segments())


def _block_table(n: int, seed: int = 0) -> pd.DataFrame:
    from postprocessing.contact_interpolation.interpolated_depth_field_io import (
        BLOCK_COLUMN_DTYPES)

    rng = np.random.default_rng(seed)
    rows = np.sort(rng.integers(0, max(n // 3, 1), n))
    return pd.DataFrame({
        "row": rows, "time_nerve": rows / 1000.0 + 0.5,
        "x": rng.normal(size=n), "y": rng.normal(size=n), "z": rng.normal(size=n),
        "signed_depth_mm": -rng.random(n), "vertex_id": rng.integers(0, 500, n),
        "is_measured": rng.random(n) < 0.1, "touch_id": rng.integers(0, 4, n),
    }).astype(BLOCK_COLUMN_DTYPES)


def _block_metadata():
    from postprocessing.contact_interpolation.interpolated_depth_field_io import (
        build_block_metadata)

    carried = {"coordinate_space": "rf_centered", "reference_ply": "f.ply",
               "reference_ply_vertex_count": "500", "dedup_epsilon": "0.5", "units": "mm",
               "sign_convention": "negative_is_penetrating", "pipeline_stage": "postprocessing",
               "schema_version": "2"}
    return build_block_metadata(carried, merged_csv="b.csv", params={"k": 1},
                                gap_counts={"interpolated": 3}, contact_mode="multi",
                                source_commit="x", source="t")


@pytest.mark.parametrize("cuts", [[], [0, 0, 5], [1, 2, 3, 250, 999],
                                  list(range(0, 1000, 97))])
def test_block_writer_equals_a_whole_table_write(tmp_path, monkeypatch, cuts):
    """Any chunking (empty chunks, cuts inside a row) gives the whole table's file."""
    from postprocessing.contact_interpolation import interpolated_depth_field_io as io

    monkeypatch.setattr(io, "_ROW_GROUP_ROWS", 128)
    table, metadata = _block_table(1000), _block_metadata()
    whole = tmp_path / "whole.parquet"
    arrow = pa.Table.from_pandas(table, schema=io._BLOCK_ARROW_SCHEMA, preserve_index=False)
    pq.write_table(arrow.replace_schema_metadata(metadata), whole, compression="zstd",
                   row_group_size=128)
    streamed = tmp_path / "streamed.parquet"
    bounds = [0, *cuts, len(table)]
    with io.BlockDepthFieldWriter(streamed) as writer:
        for lo, hi in zip(bounds, bounds[1:]):
            writer.write_chunk(table.iloc[lo:hi].reset_index(drop=True))
        writer.close(metadata)
    assert pq.read_table(streamed).equals(pq.read_table(whole), check_metadata=True)
    assert streamed.read_bytes() == whole.read_bytes()  # same row groups: same bytes
    got, _ = io.read_block_depth_field(streamed)
    pd.testing.assert_frame_equal(got, table)


def test_block_writer_refuses_unsorted_chunks_and_leaves_nothing(tmp_path):
    from postprocessing.contact_interpolation import interpolated_depth_field_io as io

    table = _block_table(100)
    path = tmp_path / "out.parquet"
    with pytest.raises(ValueError, match="sorted across chunks"):
        with io.BlockDepthFieldWriter(path) as writer:
            spill = writer._spill_dir
            writer.write_chunk(table.iloc[50:].reset_index(drop=True))
            writer.write_chunk(table.iloc[:50].reset_index(drop=True))
    assert not path.exists() and not spill.exists()
    assert list(tmp_path.iterdir()) == []

    with pytest.raises(RuntimeError, match="without close"):
        with io.BlockDepthFieldWriter(path) as writer:
            spill = writer._spill_dir
            writer.write_chunk(table)
    assert not path.exists() and not spill.exists()

    empty = tmp_path / "empty.parquet"
    with io.BlockDepthFieldWriter(empty) as writer:
        writer.close(_block_metadata())
    got, _ = io.read_block_depth_field(empty)
    assert len(got) == 0


@pytest.mark.parametrize("batch_rows", [1, 7, 333, 10 ** 9])
def test_session_streaming_equals_the_concatenation(tmp_path, batch_rows):
    from postprocessing.contact_interpolation import interpolated_depth_field_io as io

    metadata = _block_metadata()
    blocks = []
    for i, n in enumerate([400, 0, 1000]):
        path = tmp_path / f"S_block-order-0{i + 1}_interp.parquet"
        io.write_block_depth_field(_block_table(n, seed=i), metadata, path)
        blocks.append(path)
    ids = ["01", "02", "03"]
    out = tmp_path / "session.parquet"
    written = io.write_session_depth_field(blocks, ids, out, batch_rows=batch_rows)

    expected = pd.concat([
        io.read_block_depth_field(p)[0].assign(source_block_file=p.name, block_order_id=b)
        for p, b in zip(blocks, ids)], ignore_index=True)
    got, meta = read_session_depth_field(out)
    pd.testing.assert_frame_equal(got, expected)
    assert meta == written
    reference = tmp_path / "reference.parquet"
    io.write_session_depth_field(blocks, ids, reference, batch_rows=10 ** 9)
    assert pq.read_table(out).equals(pq.read_table(reference), check_metadata=True)


def test_session_streaming_refuses_a_block_unsorted_across_batches(tmp_path):
    from postprocessing.contact_interpolation import interpolated_depth_field_io as io

    table = _block_table(100)
    table = pd.concat([table.iloc[50:], table.iloc[:50]], ignore_index=True)
    path = tmp_path / "S_block-order-01_interp.parquet"
    arrow = pa.Table.from_pandas(table, schema=io._BLOCK_ARROW_SCHEMA, preserve_index=False)
    pq.write_table(arrow.replace_schema_metadata(_block_metadata()), path)
    with pytest.raises(ValueError, match="sorted"):
        io.write_session_depth_field([path], ["01"], tmp_path / "s.parquet", batch_rows=50)
    assert not (tmp_path / "s.parquet").exists()


def test_streamed_aggregated_csv_equals_the_concatenated_one(tmp_path):
    """Mixed dtypes across blocks: the per-block CSV writes follow pd.concat's typing."""
    import warnings

    aggregate = _aggregate_module()
    n = 5
    blocks = [
        pd.DataFrame({"a": np.arange(n), "b": np.arange(n) * 1.5, "flag": [True] * n,
                      "s": ["x"] * n, "only_first": np.arange(n), "nan_col": [np.nan] * n}),
        pd.DataFrame({"a": [1.0, np.nan, 3.0, 4.0, 5.0], "b": np.arange(n),
                      "flag": [np.nan] * n, "s": np.arange(n), "nan_col": ["q"] * n,
                      "late": [0.1] * n}),
        pd.DataFrame({"a": np.arange(2), "b": [np.nan, 2.0], "flag": [False, True],
                      "s": [np.nan, "y"], "nan_col": [np.nan, np.nan], "late": [1, 2]}),
        pd.DataFrame({"a": pd.Series([], dtype="int64"), "b": pd.Series([], dtype="float64")}),
    ]
    paths, ids = [], []
    for i, frame in enumerate(blocks):
        path = tmp_path / f"S_semicontrolled_block-order-0{i + 1}_merged_data_pca-xyz.csv"
        frame.to_csv(path, index=False)
        paths.append(path)
        ids.append(f"0{i + 1}")
    out = tmp_path / "S_semicontrolled_aggregated_session.csv"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        n_rows = aggregate.write_aggregated_csv(paths, ids, out, "S")

        frames = []
        for path, block_id in zip(paths, ids):
            frame = pd.read_csv(path, low_memory=False)
            frame["source_block_file"] = path.name
            frame["block_order_id"] = block_id
            frames.append(frame)
        merged = pd.concat(frames, ignore_index=True)
    reference = tmp_path / "reference.csv"
    merged.to_csv(reference, index=False)
    assert n_rows == len(merged)
    assert out.read_bytes() == reference.read_bytes()


# ======================================================== Decision 39
# The review harness renders from the pipeline stage's outputs (source
# pipeline_stage): the same frames as from its own interpolation (source
# review_interpolation) of the same morph, and the parquet is streamed one row
# group at a time.

def _anchor_rows(lead: int = 3) -> np.ndarray:
    return lead + np.arange(len(ANCHORS)) * (ROWS_PER_GAP + 1)


def _review_touches():
    from postprocessing.contact_interpolation.review_touches import Touch

    rows = _anchor_rows()
    return [Touch("S", "block-order-01", 1, 1, "tap", "one finger tip", 9.0, "light", rows[1:5]),
            Touch("S", "block-order-01", 2, 1, "tap", "one finger tip", 9.0, "light", rows[5:7])]


def _render_params():
    from postprocessing.contact_interpolation.review_video import RenderParams

    return RenderParams(sample_every_n_rows=3, playback_fps=30, cluster_eps=PARAMS.cluster_eps_mm,
                        min_cluster_size=PARAMS.min_cluster_size, colour_by="depth")


class _FrameRecorder:
    """Stands in for cv2.VideoWriter: keeps every frame written."""

    videos: list = []

    def __init__(self, *args, **kwargs):
        self.frames = []
        _FrameRecorder.videos.append(self)

    def isOpened(self):
        return True

    def write(self, image):
        self.frames.append(image.copy())

    def release(self):
        pass


def _both_sources(tmp_path: Path, **block_kwargs):
    """Stage outputs and the review harness's own CSV for one block."""
    from postprocessing.contact_interpolation.review_stage_source import StageBlockFiles
    from postprocessing.contact_interpolation.review_tasks import (
        interpolate_block_contacts, read_review_columns,
    )

    csv, parquet, ply, vertices, outputs, _ = run_stage(tmp_path, **block_kwargs)
    review_csv = tmp_path / "review" / "review.csv"
    review_csv.parent.mkdir()
    interpolate_block_contacts(csv, parquet, ply, _surface(vertices), PARAMS, review_csv,
                               tmp_path / "review" / "review.json", session="S",
                               block="block-order-01")
    return (read_review_columns(csv, review_csv), StageBlockFiles.from_csv(outputs.csv), ply,
            vertices)


def _render_both(tmp_path: Path, monkeypatch, cut=None, touches=None, **block_kwargs):
    """Both review sources of one block; ``cut`` defaults to the whole block."""
    pytest.importorskip("cv2")
    from postprocessing.contact_interpolation import review_video
    from postprocessing.contact_interpolation.review_camera import camera_from_elev_azim
    from postprocessing.contact_interpolation.review_tasks import (
        block_penetration_clim, render_block_video, render_stage_block_video,
    )
    from postprocessing.contact_interpolation.review_touch_filter import VideoCut

    cut = VideoCut("all", None, 15) if cut is None else cut
    touches = _review_touches() if touches is None else touches

    columns, files, ply, vertices = _both_sources(tmp_path, **block_kwargs)
    monkeypatch.setattr(review_video.cv2, "VideoWriter", _FrameRecorder)
    _FrameRecorder.videos = []
    colours = np.tile(np.array([[200, 170, 150]], np.uint8), (len(vertices), 1))
    camera = camera_from_elev_azim(22.0, -58.0)
    clim = block_penetration_clim(files.sidecar)
    out = tmp_path / "videos"
    review = render_block_video("S", "block-order-01", columns, touches, vertices,
                                colours, camera, clim, _render_params(), out / "a.mp4",
                                out / "a_chapters.csv", None, cut)
    stage, report = render_stage_block_video(
        "S", "block-order-01", files, touches, ply, vertices, colours, camera, clim,
        _render_params(), PARAMS, out / "b.mp4", out / "b_chapters.csv", None, cut)
    frames_a, frames_b = (v.frames for v in _FrameRecorder.videos)
    return review, stage, report, frames_a, frames_b, out


@pytest.mark.parametrize("block_kwargs", [{}, {"nan_tail_rows": 40}])
def test_stage_source_frames_are_pixel_identical_to_the_review_source(tmp_path, monkeypatch,
                                                                      block_kwargs):
    """Same morph, exact coordinates: every video frame is the same image."""
    review, stage, report, frames_a, frames_b, out = _render_both(
        tmp_path, monkeypatch, exact_grid=True, **block_kwargs)
    np.testing.assert_array_equal(review.sampled_rows, stage.sampled_rows)
    assert len(frames_a) == len(frames_b) == review.n_frames > 30
    for k, (a, b) in enumerate(zip(frames_a, frames_b)):
        assert np.array_equal(a, b), f"frame {k} differs"
    assert (out / "a_chapters.csv").read_bytes() == (out / "b_chapters.csv").read_bytes()
    assert report.n_rows_interpolated > 0


def test_stage_source_feeds_the_renderer_the_same_arrays(tmp_path):
    """Per sampled row: status, held and shown points and depths are identical."""
    from postprocessing.contact_interpolation.interpolation_rules import (
        anchor_rows_from_frame_index,
    )
    from postprocessing.contact_interpolation.review_stage_source import stage_frame_contacts
    from postprocessing.contact_interpolation.review_video import (
        aligned_sample_rows, frame_contacts_from_cells,
    )

    columns, files, _, _ = _both_sources(tmp_path, exact_grid=True)
    rows, _ = anchor_rows_from_frame_index(columns["frame_index"], "block")
    flags = columns["contact_points_is_interpolated"].to_numpy(bool)
    from_cells = list(frame_contacts_from_cells(
        original_cells=columns["contact_points"].to_numpy(object),
        interpolated_cells=columns["contact_points_interpolated"].to_numpy(object),
        depth_cells=columns["contact_depths_interpolated"].to_numpy(object),
        is_interpolated=flags, anchor_rows=rows, sampled_rows=aligned_sample_rows(rows, 3)))
    from_stage = list(stage_frame_contacts(files.interpolated, anchor_rows=rows,
                                           is_interpolated=flags,
                                           sampled_rows=aligned_sample_rows(rows, 3)))
    assert len(from_cells) == len(from_stage)
    assert {f.status for f in from_stage} == {"MEASURED", "INTERPOLATED", "NOT FILLED"}
    for a, b in zip(from_cells, from_stage):
        assert (a.row, a.status) == (b.row, b.status)
        for name in ("held_points", "held_depths", "shown_points", "shown_depths"):
            x, y = getattr(a, name), getattr(b, name)
            assert x.dtype == y.dtype == np.float64 and np.array_equal(x, y), (a.row, name)


def test_stage_source_on_measured_offsets_differs_only_below_the_csv_precision(tmp_path):
    """Real data: sidecar positions are not the CSV's; status and depths still agree."""
    from postprocessing.contact_interpolation.interpolation_rules import (
        anchor_rows_from_frame_index,
    )
    from postprocessing.contact_interpolation.review_stage_source import stage_frame_contacts
    from postprocessing.contact_interpolation.review_video import (
        aligned_sample_rows, frame_contacts_from_cells,
    )

    columns, files, _, _ = _both_sources(tmp_path)
    rows, _ = anchor_rows_from_frame_index(columns["frame_index"], "block")
    flags = columns["contact_points_is_interpolated"].to_numpy(bool)
    from_cells = frame_contacts_from_cells(
        original_cells=columns["contact_points"].to_numpy(object),
        interpolated_cells=columns["contact_points_interpolated"].to_numpy(object),
        depth_cells=columns["contact_depths_interpolated"].to_numpy(object),
        is_interpolated=flags, anchor_rows=rows, sampled_rows=aligned_sample_rows(rows, 3))
    from_stage = stage_frame_contacts(files.interpolated, anchor_rows=rows,
                                      is_interpolated=flags,
                                      sampled_rows=aligned_sample_rows(rows, 3))
    for a, b in zip(from_cells, from_stage):
        assert (a.row, a.status) == (b.row, b.status)
        np.testing.assert_array_equal(a.shown_depths, b.shown_depths)
        np.testing.assert_allclose(a.shown_points, b.shown_points, atol=0.06)
        np.testing.assert_allclose(a.held_points, b.held_points, atol=0.06)


def _group_rows(path: Path) -> list:
    """The set of ``row`` values of each row group (test-side read, not the code's)."""
    with pq.ParquetFile(path) as file:
        return [set(file.read_row_group(i, columns=["row"]).column("row").to_pylist())
                for i in range(file.num_row_groups)]


def _split_row_groups(path: Path, rows_per_group: int) -> None:
    table = pq.read_table(path)
    pq.write_table(table, path, row_group_size=rows_per_group)
    assert pq.ParquetFile(path).num_row_groups > 3


def test_stage_source_streams_one_row_group_at_a_time(tmp_path, monkeypatch):
    """Rows spanning row groups are joined, and nothing reads more than one group."""
    from postprocessing.contact_interpolation.interpolation_rules import (
        anchor_rows_from_frame_index,
    )
    from postprocessing.contact_interpolation.review_stage_source import (
        check_stage_block, read_stage_columns, stage_frame_contacts,
    )
    from postprocessing.contact_interpolation.review_video import aligned_sample_rows

    columns, files, ply, vertices = _both_sources(tmp_path, exact_grid=True)
    stage_columns = read_stage_columns(files.csv)
    rows, _ = anchor_rows_from_frame_index(stage_columns["frame_index"], "block")
    flags = stage_columns["contact_points_is_interpolated"].to_numpy(bool)

    def frames():
        return list(stage_frame_contacts(files.interpolated, anchor_rows=rows,
                                         is_interpolated=flags,
                                         sampled_rows=aligned_sample_rows(rows, 3)))

    whole = frames()  # the stage wrote one row group
    _split_row_groups(files.interpolated, 5)  # most rows now span two or more groups
    n_groups = pq.ParquetFile(files.interpolated).num_row_groups
    group_rows = _group_rows(files.interpolated)

    reads = []
    original = pq.ParquetFile.read_row_group

    def one_group(self, i, *args, **kwargs):
        table = original(self, i, *args, **kwargs)
        reads.append((i, table.num_rows))
        return table

    def forbidden(*args, **kwargs):
        raise AssertionError("a whole-file or multi-group read")

    monkeypatch.setattr(pq.ParquetFile, "read_row_group", one_group)
    for name in ("read", "read_row_groups", "iter_batches"):
        monkeypatch.setattr(pq.ParquetFile, name, forbidden)
    monkeypatch.setattr(pq, "read_table", forbidden)

    split = frames()
    check_stage_block(files, stage_columns, rows, ply, len(vertices), PARAMS, "S block-order-01")
    # Frames pass: only the groups whose rows include a sampled row (Decision 43
    # skips the others unread); check pass: every group.
    sampled = aligned_sample_rows(rows, 3)
    with_sampled = [i for i in range(n_groups)
                    if ((sampled >= min(group_rows[i])) & (sampled <= max(group_rows[i]))).any()]
    assert 0 < len(with_sampled) < n_groups  # some groups hold no sampled row
    assert [i for i, _ in reads] == with_sampled + list(range(n_groups))
    assert max(n for _, n in reads) <= 5
    assert len(split) == len(whole)
    for a, b in zip(whole, split):
        assert (a.row, a.status) == (b.row, b.status)
        for name in ("held_points", "held_depths", "shown_points", "shown_depths"):
            assert np.array_equal(getattr(a, name), getattr(b, name))


def test_check_stage_block_raises_on_disagreeing_outputs(tmp_path):
    import dataclasses

    from postprocessing.contact_interpolation.interpolation_rules import (
        anchor_rows_from_frame_index,
    )
    from postprocessing.contact_interpolation.review_stage_source import (
        check_stage_block, read_stage_columns,
    )

    _, files, ply, vertices = _both_sources(tmp_path)
    columns = read_stage_columns(files.csv)
    rows, _ = anchor_rows_from_frame_index(columns["frame_index"], "block")
    check_stage_block(files, columns, rows, ply, len(vertices), PARAMS, "S")  # consistent

    flipped = columns.copy()
    row = int(np.flatnonzero(flipped["contact_points_is_interpolated"])[0])
    flipped.loc[row, "contact_points_is_interpolated"] = False
    with pytest.raises(ValueError, match="rows interpolated"):
        check_stage_block(files, flipped, rows, ply, len(vertices), PARAMS, "S")
    with pytest.raises(ValueError, match="interpolation parameters"):
        check_stage_block(files, columns, rows, ply, len(vertices),
                          dataclasses.replace(PARAMS, k_neighbours=9), "S")
    with pytest.raises(ValueError, match="forearm vertices|PLY given"):
        check_stage_block(files, columns, rows, ply, len(vertices) + 1, PARAMS, "S")
    with pytest.raises(ValueError, match="not an anchor"):
        check_stage_block(files, columns, np.delete(rows, 1), ply, len(vertices), PARAMS,
                          "S")


def test_sidecar_contact_positions_are_the_distinct_sidecar_positions(tmp_path):
    from postprocessing.contact_interpolation.review_stage_source import (
        sidecar_contact_positions,
    )

    _, parquet, _, _ = build_block(tmp_path)
    table = pq.read_table(parquet).to_pandas()
    expected = np.unique(table[["x", "y", "z"]].to_numpy(np.float32), axis=0).astype(np.float64)
    _split_row_groups(parquet, 2)
    np.testing.assert_array_equal(sidecar_contact_positions(parquet), expected)


def _review_script(monkeypatch):
    """The review workflow script, with the stubbed ``utils`` root filled in (conftest)."""
    import importlib.util

    utils = sys.modules["utils"]
    for attribute in ("DagConfigHandler", "TaskExecutor", "path_tools"):
        monkeypatch.setattr(utils, attribute, object(), raising=False)
    spec = importlib.util.spec_from_file_location("_ci_review_decision39",
                                                  SCRIPTS_DIR / "contact_interpolation_review.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "_ci_review_decision39", module)
    spec.loader.exec_module(module)
    return module


def test_pipeline_stage_source_needs_the_interpolation_task_off(monkeypatch):
    from types import SimpleNamespace

    review = _review_script(monkeypatch)
    on = SimpleNamespace(tasks={"interpolate_contacts": {"enabled": True},
                                "render_review_videos": {"depends_on": []}})
    dependent = SimpleNamespace(tasks={"interpolate_contacts": {"enabled": False},
                                       "render_review_videos": {
                                           "depends_on": ["interpolate_contacts"]}})
    off = SimpleNamespace(tasks={"interpolate_contacts": {"enabled": False},
                                 "render_review_videos": {"depends_on": []}})
    with pytest.raises(ValueError, match="enabled to false"):
        review.require_source_tasks(on, "pipeline_stage")
    with pytest.raises(ValueError, match="depends_on"):
        review.require_source_tasks(dependent, "pipeline_stage")
    review.require_source_tasks(off, "pipeline_stage")
    review.require_source_tasks(on, "review_interpolation")


def test_pipeline_stage_source_resolves_the_stage_files(tmp_path, monkeypatch):
    from types import SimpleNamespace

    review = _review_script(monkeypatch)
    session = "2099-01-01_ST99-01"
    merged = tmp_path / "3_merged" / session
    config = SimpleNamespace(
        session_id=session, block_id="block-order-01", session_merged_output_dir=merged,
        video_primary_output_dir=tmp_path / "1_primary",
        source_video=Path(f"{session}_semicontrolled_block-order01_kinect.mkv"))
    (merged / "forearm_rf_centered").mkdir(parents=True)
    ply = merged / "forearm_rf_centered" / f"{session}_forearm.ply"
    ply.write_bytes(b"ply")
    stage = merged / "blocks_contact_interpolated"
    stage.mkdir()
    stem = f"{session}_semicontrolled_block-order-01"
    names = [f"{stem}_merged_data_pca-xyz.csv", f"{stem}_contact_depth_field_pca-xyz.parquet",
             f"{stem}_contact_depth_field_interpolated_pca-xyz.parquet",
             f"{stem}_merged_data_pca-xyz_interpolation_report.json"]
    for name in names:
        (stage / name).write_bytes(b"")

    inputs = review.resolve_session_inputs(session, [config], "rf_centered", False,
                                           "pipeline_stage")
    (block,) = inputs.blocks
    assert inputs.forearm_ply == ply
    assert [p.name for p in block.stage.as_list()] == names
    assert (block.csv, block.parquet) == (stage / names[0], stage / names[1])
    assert inputs.output_dir == merged / "contact_interpolation_review"

    with pytest.raises(ValueError, match="source_stage"):
        review.resolve_session_inputs(session, [config], "pca_calibrated", False,
                                      "pipeline_stage")
    (stage / names[3]).unlink()
    with pytest.raises(FileNotFoundError, match="interpolation_report.json"):
        review.resolve_session_inputs(session, [config], "rf_centered", False, "pipeline_stage")


def test_shipped_review_yaml_declares_its_source():
    from ruamel.yaml import YAML

    config = YAML(typ="rt").load(REVIEW_YAML.read_text(encoding="utf-8"))
    assert config["parameters"]["source"] == "review_interpolation"


# ======================================================== Decisions 42-46
# Review videos of the max-speed touches only (touch_filter speed session_max):
# the touches at the session's highest speed_metadata, back to back, with
# separator cards; names carry the speed; `all` keeps the earlier output.

# SHA-256 over every frame (and of the chapters CSV) rendered for
# build_block(exact_grid=True) with _review_touches(), identical for both review
# sources. First pinned from commit 2d233b8 (before Decisions 42-46); the frame
# hashes were re-pinned deliberately for Decisions 52-53, which change pixels
# only (trail colour and blending, ring palette, panel title, colour bar
# labels): the frame counts and the chapters CSV are unchanged. OpenCV draws
# deterministically; a different OpenCV build could change these bytes.
PRE_42_FRAMES_SHA256 = {
    "default": (100, "a61200b38180c205e6334104ead54f57f2cbc2a7ff6338d01489ed58828d0101"),
    "nan_tail_40": (78, "2ce9d94ad24eb059db0911191d4b7235d0f1268cb078cb51cd3edb09b8eb17e0"),
}
PRE_42_CHAPTERS_SHA256 = "7f72236481a383b915bca34622c49d4ebbb5123252d2c7a77b70e6153b8ec936"
# Touches of the max-speed tests: (id, anchor positions, speed). Session max 24.
SPEED_TOUCHES = [(1, [1, 2], 9.0), (2, [3, 4], 24.0), (3, [5, 6], 3.0), (4, [8, 9], 24.0)]


def _frames_sha256(frames) -> str:
    digest = hashlib.sha256()
    for frame in frames:
        digest.update(np.ascontiguousarray(frame).tobytes())
    return digest.hexdigest()


def _speed_touches(specs=SPEED_TOUCHES):
    from postprocessing.contact_interpolation.review_touches import Touch

    rows = _anchor_rows()
    return [Touch("S", "block-order-01", tid, 1, "tap", "one finger tip", speed, "light",
                  rows[positions]) for tid, positions, speed in specs]


@pytest.mark.parametrize("block_kwargs, key", [({}, "default"),
                                               ({"nan_tail_rows": 40}, "nan_tail_40")])
def test_speed_all_reproduces_the_pre_decision_42_frames(tmp_path, monkeypatch, block_kwargs,
                                                         key):
    review, stage, _, frames_a, frames_b, out = _render_both(tmp_path, monkeypatch,
                                                             exact_grid=True, **block_kwargs)
    n_frames, digest = PRE_42_FRAMES_SHA256[key]
    assert len(frames_a) == len(frames_b) == review.n_frames == n_frames
    assert _frames_sha256(frames_a) == _frames_sha256(frames_b) == digest
    assert (review.frame_rows >= 0).all()  # no separator in a whole-block video
    for name in ("a_chapters.csv", "b_chapters.csv"):
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == PRE_42_CHAPTERS_SHA256


def test_max_speed_video_holds_only_the_max_speed_touches_with_separators(tmp_path,
                                                                          monkeypatch):
    from postprocessing.contact_interpolation import review_video
    from postprocessing.contact_interpolation.review_touch_filter import VideoCut

    touches = _speed_touches()
    headers = []
    real_header = review_video._header

    def recording_header(width, lines, badge):
        headers.append(list(lines))
        return real_header(width, lines, badge)

    full, _, _, full_frames, _, _ = _render_both(tmp_path / "full", monkeypatch,
                                                 exact_grid=True, touches=touches)
    monkeypatch.setattr(review_video, "_header", recording_header)
    cut = VideoCut("session_max", 24.0, 4)
    review, stage, _, frames_a, frames_b, out = _render_both(
        tmp_path / "cut", monkeypatch, cut=cut, exact_grid=True, touches=touches)

    # Both review sources give the same video.
    assert len(frames_a) == len(frames_b)
    assert all(np.array_equal(a, b) for a, b in zip(frames_a, frames_b))
    np.testing.assert_array_equal(review.frame_rows, stage.frame_rows)

    # Touches 2 and 4 only, in time order, each first to last anchor at the
    # whole block's sampling; one 4-frame card between them.
    rows = _anchor_rows()
    block_rows = full.sampled_rows
    spans = [block_rows[(block_rows >= rows[a]) & (block_rows <= rows[b])]
             for a, b in ((3, 4), (8, 9))]
    expected = np.concatenate([spans[0], np.full(4, -1), spans[1]])
    np.testing.assert_array_equal(review.frame_rows, expected)
    assert review.n_frames == len(frames_a) == len(spans[0]) + 4 + len(spans[1])
    assert review.duration_s == review.n_frames / 30.0
    assert review.slowmo_factor == full.slowmo_factor  # same sampling, same factor

    # Data frames: the full-block video's own frames, below the header.
    header_h = review_video.HEADER_H
    full_frame_of = {int(r): k for k, r in enumerate(full.frame_rows)}
    for k, row in enumerate(review.frame_rows.tolist()):
        if row >= 0:
            assert np.array_equal(frames_a[k][header_h:],
                                  full_frames[full_frame_of[row]][header_h:]), k
    # Separator: text only, no data.
    card = review_video._separator_image(frames_a[0].shape,
                                         "next: touch 4 (24 cm/s, light)")
    for k in np.flatnonzero(review.frame_rows < 0).tolist():
        assert np.array_equal(frames_a[k], card)

    # Header block line and chapters.
    assert all("2 touches" in lines[0] and lines[0].endswith("max-speed touches only (24 cm/s)")
               for lines in headers)
    chapters = pd.read_csv(out / "a_chapters.csv")
    assert chapters["single_touch_id"].tolist() == [2, 4]
    n1 = len(spans[0])
    from postprocessing.contact_interpolation.review_touches import format_video_time
    assert chapters["video_start"].tolist() == [format_video_time(0.0),
                                                format_video_time((n1 + 4) / 30.0)]
    assert chapters["video_end"].tolist() == [format_video_time(n1 / 30.0),
                                              format_video_time(review.n_frames / 30.0)]
    assert (out / "a_chapters.csv").read_bytes() == (out / "b_chapters.csv").read_bytes()


def test_max_speed_frame_source_skips_the_row_groups_outside_the_touches(tmp_path, monkeypatch):
    from postprocessing.contact_interpolation.interpolation_rules import (
        anchor_rows_from_frame_index,
    )
    from postprocessing.contact_interpolation.review_stage_source import (
        read_stage_columns, stage_frame_contacts,
    )
    from postprocessing.contact_interpolation.review_touch_filter import VideoCut
    from postprocessing.contact_interpolation.review_video import segment_rows

    _, files, _, _ = _both_sources(tmp_path, exact_grid=True)
    columns = read_stage_columns(files.csv)
    rows, _ = anchor_rows_from_frame_index(columns["frame_index"], "block")
    flags = columns["contact_points_is_interpolated"].to_numpy(bool)
    segments, shown, _ = VideoCut("session_max", 24.0, 4).plan(rows, _speed_touches(), 3, "S")
    assert [t.single_touch_id for t in shown] == [2, 4]
    selected = segment_rows(segments)

    def frames():
        return list(stage_frame_contacts(files.interpolated, anchor_rows=rows,
                                         is_interpolated=flags, sampled_rows=selected))

    whole = frames()
    _split_row_groups(files.interpolated, 5)
    group_rows = _group_rows(files.interpolated)
    reads = []
    original = pq.ParquetFile.read_row_group

    def counted(self, i, *args, **kwargs):
        reads.append(i)
        return original(self, i, *args, **kwargs)

    monkeypatch.setattr(pq.ParquetFile, "read_row_group", counted)
    split = frames()

    wanted = [i for i, g in enumerate(group_rows)
              if ((selected >= min(g)) & (selected <= max(g))).any()]
    assert reads == wanted  # each wanted group once, in order; nothing else
    assert len(reads) < len(group_rows) / 2
    touch_ranges = [(int(s.rows[0]), int(s.rows[-1])) for s in segments]
    for i in reads:  # every group read overlaps a selected touch
        assert any(min(group_rows[i]) <= b and max(group_rows[i]) >= a for a, b in touch_ranges)
    assert [(f.row, f.status) for f in split] == [(f.row, f.status) for f in whole]
    for a, b in zip(whole, split):
        for name in ("held_points", "held_depths", "shown_points", "shown_depths"):
            assert np.array_equal(getattr(a, name), getattr(b, name))


def test_skipping_row_groups_needs_their_statistics(tmp_path):
    from postprocessing.contact_interpolation.interpolated_depth_field_io import (
        iter_block_row_groups,
    )

    _, files, _, _ = _both_sources(tmp_path, exact_grid=True)
    table = pq.read_table(files.interpolated)
    pq.write_table(table, files.interpolated, row_group_size=5, write_statistics=False)
    list(iter_block_row_groups(files.interpolated, ["row"]))  # reading every group is fine
    with pytest.raises(ValueError, match="no min/max statistics"):
        list(iter_block_row_groups(files.interpolated, ["row"], wanted_rows=np.array([40])))


def test_session_max_speed_and_names():
    from postprocessing.contact_interpolation.review_touch_filter import (
        session_max_speed, speed_filter_from_options, speed_tag, touches_at_speed,
    )

    touches = _speed_touches()
    assert session_max_speed(touches, "S") == 24.0
    assert [t.single_touch_id for t in touches_at_speed(touches[::-1], 24.0)] == [2, 4]
    assert speed_tag(24.0) == "max24cms" and speed_tag(1.5) == "max1p5cms"
    with pytest.raises(ValueError, match="no touch"):
        session_max_speed([], "S")
    assert speed_filter_from_options({"speed": "session_max"}, "w") == "session_max"
    for bad, error in (({}, KeyError), ({"speed": "fast"}, ValueError),
                       ({"speed": "all", "force": "x"}, KeyError), ("all", TypeError)):
        with pytest.raises(error):
            speed_filter_from_options(bad, "w")


def _labelled_stage_block(tmp_path: Path, block: str, touch_specs, *, mixed=False):
    """A stage block whose CSV carries touch labels: ``(id, anchor positions, speed)``."""
    csv, parquet, ply, vertices = build_block(tmp_path / "blocks_rf_centered", block=block,
                                              exact_grid=True)
    frame = pd.read_csv(csv)
    for column in ("single_touch_id", "speed_metadata", "trial_id"):
        frame[column] = np.nan
    for column in ("type_metadata", "contact_area_metadata", "force_metadata"):
        frame[column] = pd.Series([np.nan] * len(frame), dtype=object)
    rows = _anchor_rows()
    frame.loc[rows, "single_touch_id"] = 0
    for tid, positions, speed in touch_specs:
        at = rows[positions]
        frame.loc[at, ["single_touch_id", "speed_metadata", "trial_id"]] = [tid, speed, 1]
        frame.loc[at, ["type_metadata", "contact_area_metadata", "force_metadata"]] = [
            "tap", "one finger tip", "light"]
    if mixed:
        frame.loc[rows[touch_specs[0][1][0]], "speed_metadata"] = 3.0
    frame.to_csv(csv, index=False)
    outputs = _outputs(csv, parquet, tmp_path / "blocks_contact_interpolated")
    interpolate_block_on_forearm(csv, parquet, ply, _surface(vertices), PARAMS, outputs,
                                 session="S", block=f"block-order-{block}")
    return outputs.csv, ply


def _max_speed_session(tmp_path: Path, monkeypatch, review, speed_filter: str):
    from postprocessing.contact_interpolation.review_camera import CameraOptions
    from postprocessing.contact_interpolation.review_stage_source import StageBlockFiles
    from postprocessing.contact_interpolation.review_touches import FilenameLabels

    blocks = []
    for block, specs in (("01", SPEED_TOUCHES), ("02", [(1, [1, 2], 9.0), (2, [4, 5], 3.0)])):
        csv, ply = _labelled_stage_block(tmp_path, block, specs)
        files = StageBlockFiles.from_csv(csv)
        blocks.append(review.BlockInputs(f"block-order-{block}", csv, files.sidecar,
                                         tmp_path / "unused.mp4", files))
    inputs = review.SessionInputs("S", ply, blocks, tmp_path / "review")
    vertices = exact_grid_vertices()
    monkeypatch.setattr(review, "load_forearm_colours",
                        lambda _: np.tile(np.array([[200, 170, 150]], np.uint8),
                                          (len(vertices), 1)))
    options = review.RenderTaskOptions(
        include_rgb=False, render=_render_params(),
        camera=CameraOptions.from_options(
            {"mode": "auto_pca", "overrides": {"S": {"elev_deg": 22.0, "azim_deg": -58.0}}},
            "camera"),
        filename_labels=FilenameLabels.from_options(
            {"gesture": {"tap": "tap"}, "contact_size": {"one finger tip": "1-finger"}}, "labels"),
        speed_filter=speed_filter, separator_frames=4, force_processing=False)
    return inputs, options


def test_max_speed_task_names_skips_and_leaves_the_full_block_outputs_alone(tmp_path,
                                                                            monkeypatch):
    import dataclasses

    cv2 = pytest.importorskip("cv2")
    review = _review_script(monkeypatch)
    inputs, options = _max_speed_session(tmp_path, monkeypatch, review, "session_max")
    videos = inputs.output_dir / "videos"

    index = review.render_review_videos_task(inputs, options, PARAMS)
    assert index.name == "review_index_max_speed.csv"
    assert not (inputs.output_dir / "review_index.csv").exists()
    table = pd.read_csv(index, dtype=str, keep_default_na=False)
    assert table["block"].tolist() == ["block-order-01", "block-order-02"]
    assert table["skip_reason"].tolist() == ["", "no touch at session max speed"]
    assert table.loc[1, "video_path"] == "" and table.loc[1, "video_duration"] == ""
    video = videos / "block-order-01_tap_1-finger_max24cms_review.mp4"
    chapters = videos / "block-order-01_tap_1-finger_max24cms_chapters.csv"
    assert table.loc[0, "video_path"] == str(video)
    assert sorted(p.name for p in videos.iterdir()) == sorted([video.name, chapters.name])
    assert pd.read_csv(chapters)["single_touch_id"].tolist() == [2, 4]
    capture = cv2.VideoCapture(str(video))
    try:
        n_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        capture.release()
    assert n_frames == 12 + 4 + 12  # two 2-anchor touches (11 + 1 frames each) + one card

    # The whole-block run writes its own names and index next to them.
    stamps = {p.name: p.stat().st_mtime_ns for p in videos.iterdir()}
    review.render_review_videos_task(inputs, dataclasses.replace(options, speed_filter="all"),
                                     PARAMS)
    assert {p.name: p.stat().st_mtime_ns for p in videos.iterdir() if p.name in stamps} == stamps
    assert {"block-order-01_tap_1-finger_review.mp4",
            "block-order-02_tap_1-finger_review.mp4"} <= {p.name for p in videos.iterdir()}
    full = pd.read_csv(inputs.output_dir / "review_index.csv", dtype=str, keep_default_na=False)
    assert full["skip_reason"].tolist() == ["", ""]
    assert pd.read_csv(index, dtype=str, keep_default_na=False).equals(table)

    # Up to date: a second max-speed run renders nothing (checks the tagged names only).
    monkeypatch.setattr(review, "render_block", lambda *a, **k: pytest.fail("re-rendered"))
    review.render_review_videos_task(inputs, options, PARAMS)


def test_max_speed_task_raises_on_a_touch_with_two_speeds(tmp_path, monkeypatch):
    review = _review_script(monkeypatch)
    csv, _ = _labelled_stage_block(tmp_path, "01", SPEED_TOUCHES, mixed=True)
    block = review.BlockInputs("block-order-01", csv, csv, csv, None)
    with pytest.raises(ValueError, match="speed_metadata' takes 2 values"):
        review.block_touches("S", block)


def test_render_options_require_touch_filter_and_separator_frames(monkeypatch):
    from types import SimpleNamespace

    from ruamel.yaml import YAML

    review = _review_script(monkeypatch)
    config = YAML(typ="rt").load(REVIEW_YAML.read_text(encoding="utf-8"))
    shipped = dict(config["tasks"]["render_review_videos"]["options"])
    assert dict(shipped["touch_filter"]) == {"speed": "all"}
    assert shipped["separator_frames"] == 15

    def options_with(**changes):
        options = {**shipped, **changes}
        options = {k: v for k, v in options.items() if v is not None}
        dag = SimpleNamespace(get_task_options=lambda task: options)
        return review.render_options(dag, PARAMS)

    parsed = options_with()
    assert (parsed.speed_filter, parsed.separator_frames) == ("all", 15)
    assert options_with(touch_filter={"speed": "session_max"}).speed_filter == "session_max"
    with pytest.raises(KeyError, match="touch_filter"):
        options_with(touch_filter=None)
    with pytest.raises(KeyError, match="separator_frames"):
        options_with(separator_frames=None)
    for bad in (0, 2.5, True):
        with pytest.raises(ValueError, match="separator_frames"):
            options_with(separator_frames=bad)


# ------------------------------------------- Decision 54: touch scope, in_valid_touch

# single_touch_id of the ten anchors of build_block(): touches 1-4, with gaps
# between two touches, into and out of "no touch" (0), and between two 0s.
TOUCH_LABELS = [0, 1, 1, 2, 2, 0, 3, 3, 4, 4]


def _scoped_run(tmp_path: Path, scope: str, **block_kwargs):
    import dataclasses

    csv, parquet, ply, vertices = build_block(tmp_path / "blocks_rf_centered",
                                              touch_labels=TOUCH_LABELS, **block_kwargs)
    outputs = _outputs(csv, parquet, tmp_path / "blocks_contact_interpolated")
    counts = interpolate_block_on_forearm(csv, parquet, ply, _surface(vertices),
                                          dataclasses.replace(PARAMS, touch_scope=scope),
                                          outputs, session="S", block="block-order-01")
    return csv, outputs, counts


def _anchor_labels(csv: Path):
    frame = pd.read_csv(csv)
    rows = np.flatnonzero(frame["frame_index"].notna().to_numpy())
    return frame, rows, frame["single_touch_id"].to_numpy()[rows].astype(int)


def test_touch_scope_rules():
    from postprocessing.contact_interpolation.interpolation_rules import (
        apply_touch_scope, touch_id_per_row, touch_ids_at_anchors)

    ids = np.array([1, 1, 2, 2, 0, 0, 3])
    assert apply_touch_scope([0, 1, 2, 3, 4, 5], ids, "within_touch") == ([0, 2], 4)
    assert apply_touch_scope([0, 1, 2, 3, 4, 5], ids, "any") == ([0, 1, 2, 3, 4, 5], 0)
    with pytest.raises(ValueError, match="touch_scope"):
        apply_touch_scope([0], ids, "touch")
    # Carried forward from each anchor up to the next; 0 before the first.
    np.testing.assert_array_equal(touch_id_per_row(10, np.array([2, 5, 8]), np.array([3, 0, 7])),
                                  [0, 0, 3, 3, 3, 0, 0, 0, 7, 7])
    np.testing.assert_array_equal(touch_id_per_row(3, np.array([], np.int64),
                                                   np.array([], np.int64)), [0, 0, 0])
    labels = np.array([np.nan, 2.0, np.nan, 0.0])
    np.testing.assert_array_equal(touch_ids_at_anchors(labels, np.array([1, 3]), "b"), [2, 0])


@pytest.mark.parametrize("bad", [np.nan, 1.5, -1.0, np.inf])
def test_touch_label_must_be_an_integer_at_least_zero_on_every_anchor(bad):
    from postprocessing.contact_interpolation.interpolation_rules import touch_ids_at_anchors

    labels = np.array([np.nan, 2.0, np.nan, 0.0])
    labels[3] = bad
    with pytest.raises(ValueError, match=r"row 3 \(a Kinect-frame row\): touch label"):
        touch_ids_at_anchors(labels, np.array([1, 3]), "b")


@pytest.mark.parametrize("scope", ["within_touch", "any"])
@pytest.mark.parametrize("bad", [np.nan, 2.5, -3.0])
def test_stage_raises_on_a_missing_or_invalid_touch_label(tmp_path, scope, bad):
    import dataclasses

    csv, parquet, ply, vertices = build_block(tmp_path / "in", touch_labels=TOUCH_LABELS)
    frame = pd.read_csv(csv)
    frame.loc[int(np.flatnonzero(frame["frame_index"].notna())[4]), "single_touch_id"] = bad
    frame.to_csv(csv, index=False)
    outputs = _outputs(csv, parquet, tmp_path / "out")
    with pytest.raises(ValueError, match="touch label"):
        interpolate_block_on_forearm(csv, parquet, ply, _surface(vertices),
                                     dataclasses.replace(PARAMS, touch_scope=scope), outputs,
                                     session="S", block="block-order-01")
    assert not outputs.csv.exists() and not outputs.interpolated_depth_field.exists()


def test_stage_raises_without_a_touch_label_column(tmp_path):
    csv, parquet, ply, vertices = build_block(tmp_path / "in")
    pd.read_csv(csv).drop(columns="single_touch_id").to_csv(csv, index=False)
    with pytest.raises(KeyError, match="single_touch_id"):
        interpolate_block_on_forearm(csv, parquet, ply, _surface(vertices), PARAMS,
                                     _outputs(csv, parquet, tmp_path / "out"),
                                     session="S", block="block-order-01")


def test_within_touch_fills_only_gaps_inside_one_validated_touch(tmp_path):
    csv, within, c_within = _scoped_run(tmp_path / "within", "within_touch")
    _, anyone, c_any = _scoped_run(tmp_path / "any", "any")
    _, rows, labels = _anchor_labels(csv)
    flags_w = pd.read_csv(within.csv)["contact_points_is_interpolated"].to_numpy()
    flags_a = pd.read_csv(anyone.csv)["contact_points_is_interpolated"].to_numpy()

    # Gaps filled under 'any', split by the touch rule.
    same, boundary = [], []
    for k in range(len(rows) - 1):
        if flags_a[rows[k] + 1]:
            (same if labels[k] > 0 and labels[k] == labels[k + 1] else boundary).append(k)
    assert same and boundary  # the fixture exercises both
    expected = np.zeros_like(flags_a)
    for k in same:
        expected[rows[k] + 1:rows[k + 1]] = True
    np.testing.assert_array_equal(flags_w, expected)

    assert (c_within.interpolated, c_within.touch_boundary) == (len(same), len(boundary))
    assert (c_any.interpolated, c_any.touch_boundary) == (len(same) + len(boundary), 0)
    for reason in ("onset", "offset", "frame_skip", "no_contact", "no_nerve_time_rows",
                   "no_nerve_time_anchors"):
        assert getattr(c_within, reason) == getattr(c_any, reason)
    assert c_within.rows_interpolated == int(flags_w.sum())

    # The gaps kept are filled exactly as under 'any'.
    t_w, meta_w = read_block_depth_field(within.interpolated_depth_field)
    t_a, meta_a = read_block_depth_field(anyone.interpolated_depth_field)
    kept = t_a[t_a["is_measured"] | flags_w[t_a["row"].to_numpy()]].reset_index(drop=True)
    pd.testing.assert_frame_equal(t_w, kept)
    assert json.loads(meta_w["gap_counts"])["touch_boundary"] == len(boundary)
    assert meta_w["param_touch_scope"] == "within_touch" and meta_a["param_touch_scope"] == "any"
    report = json.loads(within.report.read_text())
    assert report["gap_counts"]["touch_boundary"] == len(boundary)
    assert report["params"]["touch_scope"] == "within_touch"


def test_in_valid_touch_is_each_anchor_label_carried_forward(tmp_path):
    # A NaN tail of 40 rows holds the last two anchors (both of touch 4).
    csv, outputs, counts = _scoped_run(tmp_path, "within_touch", lead=3, nan_tail_rows=40)
    frame, rows, labels = _anchor_labels(csv)
    written = pd.read_csv(outputs.csv)
    touch = written["in_valid_touch"].to_numpy()
    assert written["in_valid_touch"].dtype == np.int64

    assert (touch[:rows[0]] == 0).all()  # before the first Kinect frame
    np.testing.assert_array_equal(touch[rows], labels)  # = single_touch_id on anchors
    for k, row in enumerate(rows):  # carried up to the next Kinect frame
        stop = rows[k + 1] if k + 1 < len(rows) else len(touch)
        assert (touch[row:stop] == labels[k]).all()
    first_nan = int(np.flatnonzero(frame["time_nerve"].isna())[0])
    assert counts.no_nerve_time_anchors == 2
    assert (touch[first_nan:] > 0).all()  # outside the nerve span: the carried value

    flags = written["contact_points_is_interpolated"].to_numpy()
    assert flags.any() and (touch[flags] > 0).all()  # never outside a validated touch
    table, _ = read_block_depth_field(outputs.interpolated_depth_field)
    np.testing.assert_array_equal(table["touch_id"].to_numpy(), touch[table["row"].to_numpy()])
    report = json.loads(outputs.report.read_text())
    assert report["n_rows_in_valid_touch"] == int((touch > 0).sum())


def test_session_depth_field_carries_touch_id_and_refuses_the_old_version(tmp_path):
    aggregate = _aggregate_module()
    csvs, parquets, ply = _two_block_session(tmp_path)
    out_csv = tmp_path / "S_semicontrolled_aggregated_session.csv"
    out_parquet = tmp_path / "S_semicontrolled_aggregated_contact_depth_field_interpolated.parquet"
    aggregate.aggregate_session_blocks(csvs, out_csv, input_parquets=parquets,
                                       aggregated_parquet_path=out_parquet, forearm_ply_path=ply)
    merged = pd.read_csv(out_csv)
    blocks = [pd.read_csv(p) for p in csvs]
    np.testing.assert_array_equal(merged["in_valid_touch"].to_numpy(),
                                  np.concatenate([b["in_valid_touch"].to_numpy() for b in blocks]))
    table, meta = read_session_depth_field(out_parquet)
    assert meta["schema_version"] == "2" and table["touch_id"].dtype == np.int32
    np.testing.assert_array_equal(
        table["touch_id"].to_numpy(),
        np.concatenate([read_block_depth_field(p)[0]["touch_id"].to_numpy() for p in parquets]))

    _rewrite_metadata(out_parquet, schema_version="1")
    with pytest.raises(ValueError, match="outdated.*Recompute"):
        read_session_depth_field(out_parquet)
    _rewrite_metadata(out_parquet, schema_version="4")
    with pytest.raises(ValueError, match="schema_version"):
        read_session_depth_field(out_parquet)


def test_old_block_parquets_are_refused_by_every_reader(tmp_path):
    from postprocessing.contact_interpolation.interpolated_depth_field_io import (
        iter_block_row_groups, write_session_depth_field)

    _, _, _, _, outputs, _ = run_stage(tmp_path)
    _rewrite_metadata(outputs.interpolated_depth_field, schema_version="2")
    with pytest.raises(ValueError, match="outdated.*Recompute"):
        next(iter_block_row_groups(outputs.interpolated_depth_field, ["row"]))
    with pytest.raises(ValueError, match="outdated.*Recompute"):
        write_session_depth_field([outputs.interpolated_depth_field], ["01"],
                                  tmp_path / "session.parquet")
    assert not (tmp_path / "session.parquet").exists()


def test_review_stage_source_checks_touch_ids_and_refuses_old_stage_csvs(tmp_path):
    from postprocessing.contact_interpolation.interpolation_rules import (
        anchor_rows_from_frame_index)
    from postprocessing.contact_interpolation.review_stage_source import (
        check_stage_block, read_stage_columns)

    _, files, ply, vertices = _both_sources(tmp_path)
    columns = read_stage_columns(files.csv)
    rows, _ = anchor_rows_from_frame_index(columns["frame_index"], "block")
    check_stage_block(files, columns, rows, ply, len(vertices), PARAMS, "S")  # consistent
    wrong = columns.copy()
    wrong.loc[int(rows[2]), "in_valid_touch"] += 1
    with pytest.raises(ValueError, match="touch_id"):
        check_stage_block(files, wrong, rows, ply, len(vertices), PARAMS, "S")

    old = pd.read_csv(files.csv).drop(columns="in_valid_touch")
    old.to_csv(files.csv, index=False)
    with pytest.raises(KeyError, match="Decision 54"):
        read_stage_columns(files.csv)


def test_shipped_yamls_scope_interpolation_within_touches():
    from ruamel.yaml import YAML

    yaml = YAML(typ="rt")
    stage = yaml.load(WORKFLOW_YAML.read_text(encoding="utf-8"))
    review = yaml.load(REVIEW_YAML.read_text(encoding="utf-8"))
    assert stage["tasks"]["interpolate_contacts_on_forearm"]["options"]["touch_scope"] == \
        "within_touch"
    assert review["tasks"]["interpolate_contacts"]["options"]["touch_scope"] == "within_touch"
