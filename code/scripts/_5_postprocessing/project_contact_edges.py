"""Postprocessing step 6b: project the contact points at the touch edges.

Between ``interpolate_contacts_on_forearm`` and ``aggregate_session``. The contact morph fills a
gap only between two contact frames, so a touch begins abruptly at its first contact frame and
ends abruptly after its last. This stage fills the two edge gaps of every touch (the 1 kHz rows
between the first contact frame and the Kinect frame before it, and between the last contact frame
and the one after it) with the per-point edge projection of
``postprocessing.contact_interpolation.edge_projection`` (model, rules and the time-rescale are
described there): each contacted forearm vertex of the edge frame is carried back (onset) or
forward (offset) along the hand's measured velocity at constant velocity, so it enters (leaves)
contact when its depth reaches 0.

The stage rewrites each block of ``blocks_contact_interpolated/`` in place:

* ``<block>_contact_depth_field_interpolated_pca-xyz.parquet``: schema version 4 = version 3 plus
  the bool column ``is_edge_projected``; the projected entries are added with ``is_measured`` False,
  ``is_edge_projected`` True, ``signed_depth_mm`` < 0 and ``touch_id`` of the touch;
* ``<block>_merged_data_pca-xyz.csv``: the new column ``contact_points_is_edge_projected`` (True on
  the gap rows between an edge frame and its neighbour), and on those rows ``contact_depth_1khz`` and
  ``contact_area_1khz`` derived from the projected vertex set (empty before). On a row that holds
  projected contact ``in_valid_touch`` becomes the touch's label (step 6 carries the previous
  non-contact frame's label onto the onset rows). ``contact_points`` and every other column are
  untouched except ``contact_detected``, which is set to 1 on every edge row (the projected contact is
  contact, so a mask by ``contact_detected`` keeps the projected ramps; on the offset rows it already was 1,
  carried from the last contact frame, on the onset rows it was 0). ``single_touch_id`` is empty on those rows and
  stays so; ``contact_points_is_interpolated`` stays False on projected rows;
* ``<block>_interpolation_report.json``: the key ``edge_projection`` (the options, the counts and
  the run time), which is also the stage's up-to-date marker.

Idempotent and rerunnable: a block whose report already records the same options is skipped; with
``force_processing`` or other options the projected rows of an earlier run are replaced. A block
step 6 has just rewritten has no ``edge_projection`` key and is projected again. Measured entries
are never changed. A touch edge is skipped, with the reason counted in the report, when it has no
adjacent non-contact neighbour frame, no velocity, or no measured depths.

Inputs besides the block outputs: the hand motion of each block (``..._handmodel_motion_stabilised.npz``,
camera frame), the registration transforms of the session (``None`` = single-forearm session,
identity), the deduplicated forearm PLY (surface normals) and, optionally, the forearm mesh OBJ
(contact area; without it the area of projected rows stays empty).
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from pathlib import Path
from typing import List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from postprocessing.contact_interpolation import edge_projection_block as block_io
from postprocessing.contact_interpolation.edge_projection import EdgeProjectionParams
from postprocessing.contact_interpolation.interpolation_rules import require_touch_scope

logger = logging.getLogger(__name__)

TASK_NAME = "project_contact_edges"
BLOCK_ORDER = re.compile(r"block-order-(\d+)")


def report_path_for_csv(csv: Path) -> Path:
    return csv.with_name(f"{csv.stem}_interpolation_report.json")


def _block_is_projected(csv: Path, report: Mapping, params: EdgeProjectionParams) -> bool:
    """True if the block's report records this projection and its CSV carries the flag column."""
    entry = report.get(block_io.REPORT_KEY)
    if (not entry or entry.get("params") != params_dict(params)
            or entry.get("rules_version") != block_io.RULES_VERSION):
        return False
    return block_io.EDGE_FLAG_COL in pd.read_csv(csv, nrows=0).columns


def params_dict(params: EdgeProjectionParams) -> dict:
    return {"min_normal_speed_mm_s": params.min_normal_speed_mm_s,
            "unprojectable": params.unprojectable,
            "rescale_if_clamped_share_above": params.rescale_if_clamped_share_above}


def _rotation_of(registration: Optional[Mapping], session_id: str, block: str, csv: Path):
    """The 3x3 rotation of the registration transform in force at a frame (identity if none).

    The ICP registration maps raw Kinect points to registered ones, per block and frame schedule
    (``get_transform_schedule``); the hand motion is in the raw camera frame. A single-forearm
    session has no transforms: identity.
    """
    if registration is None:
        return np.eye(3)
    from preprocessing.forearm_extraction.registration.csv_spatial_transformer import get_transform_schedule
    last_frame = int(pd.read_csv(csv, usecols=["frame_index"])["frame_index"].max())
    schedule = get_transform_schedule(registration, f"{session_id}_semicontrolled_block-order{block}",
                                      last_frame)

    def rotation(frame: int) -> np.ndarray:
        use = [m for start, m in schedule if start <= frame]
        return np.asarray(use[-1], dtype=np.float64)[:3, :3] if use else np.eye(3)

    return rotation


def project_contact_edges(
    input_files: Sequence[Path],
    input_parquets: Sequence[Path],
    *,
    session_id: str,
    hand_motion_files: Sequence[Path],
    forearm_rf_centered_ply: Path,
    forearm_deduped_ply: Path,
    registration_transforms_path: Optional[Path],
    forearm_mesh_obj: Optional[Path],
    edge_options: Mapping,
    force_processing: bool,
) -> Tuple[List[Path], List[Path]]:
    """Project the touch edges of every block of one session, in place.

    Args:
        input_files: ``blocks_contact_interpolated/`` CSVs (step 6 outputs).
        input_parquets: Their interpolated depth fields, index-aligned.
        session_id: Names the session in messages and the registration keys.
        hand_motion_files: Each block's stabilised hand motion npz (``translations`` in mm,
            ``timestamps`` in s, camera frame), index-aligned.
        forearm_rf_centered_ply: The forearm the depth field's vertex ids index.
        forearm_deduped_ply: The same forearm with the vertex normals, in the registered frame.
        registration_transforms_path: ``<session>_registration_transforms.json``, or ``None``
            (a missing file is a single-forearm session).
        forearm_mesh_obj: The forearm's triangle mesh for the contact area, or ``None`` / a missing
            file for no area.
        edge_options: The task's DAG options without ``force_processing``: exactly the fields of
            ``EdgeProjectionParams``.
        force_processing: Project every block again.

    Returns:
        ``(csvs, interpolated_depth_fields)``, the input paths (rewritten in place).

    Raises:
        ValueError: on no input, a length mismatch, a file name without ``block-order-NN`` or an
            invalid option.
        FileNotFoundError: if an input is missing.
    """
    params = EdgeProjectionParams.from_options(edge_options, f"tasks.{TASK_NAME}.options")
    if not isinstance(force_processing, bool):
        raise TypeError(f"tasks.{TASK_NAME}.options.force_processing must be a bool, "
                        f"got {force_processing!r}")
    csvs = [Path(p) for p in input_files]
    parquets = [Path(p) for p in input_parquets]
    motions = [Path(p) for p in hand_motion_files]
    if not csvs:
        raise ValueError(f"{session_id}: {TASK_NAME} received no block CSV")
    if not (len(csvs) == len(parquets) == len(motions)):
        raise ValueError(f"{session_id}: {len(csvs)} CSV(s), {len(parquets)} depth field(s) and "
                         f"{len(motions)} hand motion file(s); they are matched by position")
    required = [*csvs, *parquets, *motions, Path(forearm_rf_centered_ply), Path(forearm_deduped_ply)]
    missing = [p for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{session_id}: {TASK_NAME} input(s) missing: "
                               + ", ".join(str(p) for p in missing))

    shared = None       # per session, built only when a block needs it
    for csv, parquet, motion in zip(csvs, parquets, motions):
        found = BLOCK_ORDER.search(csv.name)
        if found is None:
            raise ValueError(f"{csv.name}: no 'block-order-NN' in the file name")
        block = found.group(1)
        report_path = report_path_for_csv(csv)
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if not force_processing and _block_is_projected(csv, report, params):
            logger.info("%s block-order-%s: edge projection up to date", session_id, block)
            continue
        if shared is None:
            vertices = block_io.read_ply_vertices(Path(forearm_rf_centered_ply))
            points, normals = block_io.read_ply_vertices(Path(forearm_deduped_ply), with_normals=True)
            mesh = Path(forearm_mesh_obj) if forearm_mesh_obj is not None else None
            triangles = (block_io.read_mesh_triangles(mesh, vertices)
                         if mesh is not None and mesh.exists() else None)
            reg_path = Path(registration_transforms_path) if registration_transforms_path else None
            registration = (json.loads(reg_path.read_text(encoding="utf-8"))["transforms"]
                            if reg_path is not None and reg_path.exists() else None)
            shared = (vertices, block_io.inward_normals(points, normals, session_id), triangles,
                      registration)
        vertices, inward, triangles, registration = shared
        started = time.perf_counter()
        scope = require_touch_scope(report["params"]["touch_scope"], csv.name)
        with np.load(motion) as npz:
            translations = npz["translations"].astype(np.float64)
            timestamps = npz["timestamps"].astype(np.float64)
        result = block_io.project_block(
            csv, parquet, mesh_vertices=vertices, inward=inward, triangles=triangles,
            translations=translations, timestamps=timestamps,
            rotation=_rotation_of(registration, session_id, block, csv), params=params,
            touch_scope=scope, source=f"{session_id} block-order-{block}")
        block_io.write_projected_block(result, csv, parquet, csv, parquet, params)
        summary = block_io.summarise_edges(result["records"], result)
        report[block_io.REPORT_KEY] = {
            "params": params_dict(params), "rules_version": block_io.RULES_VERSION, "summary": summary,
            "rule": "per-point projection of the first and last contact frame of each touch along "
                    "the hand's measured velocity (edge_projection); rows between an edge frame and "
                    "its non-contact neighbour are flagged contact_points_is_edge_projected",
            "runtime_s": round(time.perf_counter() - started, 1)}
        temp = report_path.with_name(report_path.name + ".partial")
        temp.write_text(json.dumps(report, indent=2), encoding="utf-8")
        os.replace(temp, report_path)
        logger.info("%s block-order-%s: %d edge(s), %d projected, %d rescaled", session_id, block,
                    summary["edges"], summary["edges_projected"], summary["edges_rescaled"])
    return csvs, parquets
