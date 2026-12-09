"""Edge projection of one finished block output (prototype; see ``edge_projection``).

Reads the stage output of a block (``blocks_contact_interpolated``: CSV + interpolated depth-field
parquet), the hand motion and the forearm, finds the touch edges, projects each (``edge_projection``)
and writes a *copy* of the block output with the projected edge rows:

* parquet, schema version 4 = version 3 plus the column ``is_edge_projected`` (bool); projected rows
  have ``is_measured`` False, the touch's ``touch_id`` and ``signed_depth_mm`` < 0 (penetrating);
* CSV: the cells ``contact_depth_1khz`` and ``contact_area_1khz`` of the edge rows, computed from the
  projected vertex set, and a new column ``contact_points_is_edge_projected``. Every other byte is
  kept; in particular ``contact_points_is_interpolated`` stays False on edge rows (it marks the morph's
  rows). ``in_valid_touch`` of an edge row that holds projected contact becomes its touch's label (step 6
  carries the label of the previous, non-contact Kinect frame onto the onset gap rows, which would
  contradict the parquet ``touch_id`` of the same row's entries).
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .edge_projection import (
    CLASS_CLAMPED, CLASS_PROJECTED, CLASS_UNPROJECTABLE, EdgeProjectionParams, local_triangles,
    project_edge, triangle_area_series)
from .interpolation_rules import (
    anchor_rows_from_frame_index, clip_anchors_to_nerve_span, touch_id_per_row, touch_ids_at_anchors)

CONTACT_COL = "contact_detected"
# Version of what the stage writes besides the projected entries; part of the report key, so a block
# projected by an earlier version is projected again. 2: contact_detected = 1 on the edge rows.
RULES_VERSION = 2
REPORT_KEY = "edge_projection"      # key of the block's interpolation report written by the stage
EDGE_FLAG_COL = "contact_points_is_edge_projected"
EDGE_SCHEMA_VERSION = "4"
SKIP_REASONS = ("no_neighbour", "frame_skip", "neighbour_in_contact", "no_gap_rows",
                "no_measured_depths", "no_velocity", "no_normal_inward")


@dataclass
class EdgeRecord:
    """What happened at one touch edge."""

    side: str
    anchor_row: int
    frame: int
    touch_id: int
    status: str                       # "projected" or a skip reason
    neighbour_row: int = -1
    neighbour_frame: int = -1
    velocity_source: str = ""         # "two_frame" | "one_sided" | ""
    speed_mm_s: float = float("nan")  # |v|
    n_vertices: int = 0
    n_clamped: int = 0
    n_unprojectable: int = 0
    n_gap_rows: int = 0
    area_scale: float = float("nan")
    delay_fraction: List[float] = field(default_factory=list)
    s_values: Optional[np.ndarray] = None
    rescaled: bool = False            # edge_projection_rescaled
    scale: float = 1.0                # the time-scale factor k of a rescaled edge
    clamp_share_before: float = 0.0   # share of projectable vertices outside the gap before rescaling
    t_edge: float = float("nan")      # nerve time of the edge frame (first / last contact frame)
    t_extreme: float = float("nan")   # earliest projected vertex start (onset) / latest end (offset)
    t_median: float = float("nan")    # median projected vertex start / end


def read_ply_vertices(path: Path, with_normals: bool = False):
    import plyfile
    data = plyfile.PlyData.read(str(path))["vertex"].data
    xyz = np.c_[data["x"], data["y"], data["z"]].astype(np.float64)
    if not with_normals:
        return xyz
    return xyz, np.c_[data["nx"], data["ny"], data["nz"]].astype(np.float64)


def inward_normals(points: np.ndarray, normals: np.ndarray, source: str) -> np.ndarray:
    """Unit normals pointing into the skin, in the frame of ``points`` (the registered frame).

    The Kinect sees the outer surface, so a normal is outward when it points to the camera (the
    origin of the frame the cloud was captured in, which the registration moves by a few mm only).
    Fewer than 95 % of the normals pointing that way raises (it is 97-100 % on the sessions); the rest are flipped.
    """
    to_camera = -points / np.linalg.norm(points, axis=1)[:, None]
    outward = (normals * to_camera).sum(axis=1) > 0
    if outward.mean() < 0.95:
        raise ValueError(f"{source}: only {100 * outward.mean():.1f} % of the forearm normals "
                         "point to the camera; their orientation is not usable")
    out = np.where(outward[:, None], normals, -normals)
    return -out / np.linalg.norm(out, axis=1)[:, None]


def read_mesh_triangles(obj: Path, ply_vertices: np.ndarray) -> np.ndarray:
    """Triangles of the forearm mesh (OBJ) as indices into ``ply_vertices`` (exact coordinates)."""
    from scipy.spatial import cKDTree
    verts, faces = [], []
    with open(obj, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("v "):
                verts.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("f "):
                faces.append([int(p.split("/")[0]) - 1 for p in line.split()[1:4]])
    verts = np.asarray(verts)
    dist, index = cKDTree(ply_vertices).query(verts)
    if dist.max() > 1e-6:
        raise ValueError(f"{obj.name}: its vertices are not vertices of the forearm PLY "
                         f"(largest distance {dist.max():.3g})")
    return index[np.asarray(faces)]


def find_edges(rows, frames, in_contact, touch_ids, within_touch) -> List[dict]:
    """Every first and last contact frame of a touch, with its neighbour or the reason it has none.

    A touch is a maximal run of anchors in contact, on consecutive frames and (``within_touch``)
    with one touch label > 0 (the links the gap rule fills).
    """
    n = len(rows)

    def in_touch(k):
        return bool(in_contact[k]) and ((not within_touch) or touch_ids[k] > 0)

    def linked(a, b):
        if not (in_contact[a] and in_contact[b] and frames[b] - frames[a] == 1):
            return False
        return (not within_touch) or (touch_ids[a] == touch_ids[b] and touch_ids[a] > 0)

    edges = []
    for k in range(n):
        if not in_touch(k):
            continue
        for side, nb, boundary in (("onset", k - 1, k == 0 or not linked(k - 1, k)),
                                   ("offset", k + 1, k == n - 1 or not linked(k, k + 1))):
            if not boundary:
                continue
            reason = None
            if not (0 <= nb < n):
                reason = "no_neighbour"
            elif abs(int(frames[nb]) - int(frames[k])) != 1:
                reason = "frame_skip"
            elif in_contact[nb]:
                reason = "neighbour_in_contact"
            elif abs(int(rows[nb]) - int(rows[k])) <= 1:
                reason = "no_gap_rows"
            edges.append({"side": side, "k": k, "nb": nb, "reason": reason})
    return edges


def hand_velocity(translations, timestamps, frame_edge, frame_nb, side, frame_in_touch,
                  rotation) -> tuple:
    """Hand velocity (mm/s) in the registered frame and how it was obtained.

    Two-frame difference between the edge frame and its neighbour (onset: neighbour before; offset:
    after). If either pose is not finite, the one-sided difference inside the touch (onset: edge ->
    next frame; offset: previous -> edge frame), when that frame is in the touch. ``("", None)`` if
    neither exists.
    """
    n = len(translations)

    def ok(f):
        return 0 <= f < n and np.isfinite(translations[f]).all() and np.isfinite(timestamps[f])

    def diff(a, b):
        return rotation @ ((translations[b] - translations[a]) / (timestamps[b] - timestamps[a]))

    a, b = (frame_nb, frame_edge) if side == "onset" else (frame_edge, frame_nb)
    if ok(a) and ok(b):
        return "two_frame", diff(a, b)
    inner = frame_edge + 1 if side == "onset" else frame_edge - 1
    if frame_in_touch(inner) and ok(frame_edge) and ok(inner):
        a, b = (frame_edge, inner) if side == "onset" else (inner, frame_edge)
        return "one_sided", diff(a, b)
    return "", None


def project_block(
    csv_path: Path, parquet_path: Path, *, mesh_vertices: np.ndarray, inward: np.ndarray,
    triangles: np.ndarray, translations: np.ndarray, timestamps: np.ndarray, rotation: np.ndarray,
    params: EdgeProjectionParams, touch_scope: str, source: str,
) -> dict:
    """Project every touch edge of one block output; nothing is written.

    Returns a dict with ``records`` (``EdgeRecord``s), ``edge_table`` (the new parquet rows, one per
    projected vertex per gap row, columns of schema 4 without ``is_measured``/flag), ``rows`` /
    ``depth_1khz`` / ``area_1khz`` (per edge row of the CSV) and ``edge_rows`` (mask over CSV rows).
    """
    header = pd.read_csv(csv_path, nrows=0).columns
    flag_col = [EDGE_FLAG_COL] if EDGE_FLAG_COL in header else []
    table = pd.read_csv(csv_path, usecols=["time_nerve", "frame_index", "single_touch_id",
                                          "contact_area", "in_valid_touch", CONTACT_COL, *flag_col],
                        dtype=str, na_filter=False, low_memory=False)
    n_rows = len(table)
    times = pd.to_numeric(table["time_nerve"].replace("", np.nan)).to_numpy(np.float64)
    frame_index = pd.to_numeric(table["frame_index"].replace("", np.nan)).to_numpy(np.float64)
    all_rows, all_frames = anchor_rows_from_frame_index(frame_index, source)
    span = clip_anchors_to_nerve_span(times, all_rows, all_frames, source)
    rows, frames = span.rows, span.frames
    touch = pd.to_numeric(table["single_touch_id"].replace("", np.nan)).to_numpy(np.float64)
    anchor_touch = touch_ids_at_anchors(touch, rows, source)
    # in_valid_touch as step 6 wrote it (every anchor's label carried forward), the value of every
    # row that is not a projected row; checked against the file outside the rows of an earlier run
    base_touch = touch_id_per_row(n_rows, all_rows, touch_ids_at_anchors(touch, all_rows, source))
    in_valid_touch = pd.to_numeric(table["in_valid_touch"]).to_numpy(np.int64)
    earlier = (table[EDGE_FLAG_COL] == "True").to_numpy() if flag_col else np.zeros(n_rows, bool)
    stale = (in_valid_touch != base_touch) & ~earlier
    # contact_detected as the merge wrote it: each Kinect frame's value carried forward (0 before the first)
    contact_at_frames = pd.to_numeric(table[CONTACT_COL]).to_numpy(np.int64)
    if not np.isin(contact_at_frames, (0, 1)).all():
        raise ValueError(f"{source}: {CONTACT_COL} holds values other than 0 and 1")
    base_contact = touch_id_per_row(n_rows, all_rows, contact_at_frames[all_rows])
    stale_contact = (contact_at_frames != base_contact) & ~earlier
    if stale_contact.any():
        raise ValueError(f"{source}: {CONTACT_COL} differs from the carried value of its Kinect "
                         f"frame on row {int(np.flatnonzero(stale_contact)[0])}")
    if stale.any():
        raise ValueError(f"{source}: in_valid_touch differs from the touch labels of the Kinect "
                         f"frames on row {int(np.flatnonzero(stale)[0])}; recompute the block with "
                         "interpolate_contacts_on_forearm first")
    area_cells = pd.to_numeric(table["contact_area"].replace("", np.nan)).to_numpy(np.float64)

    # only the measured rows are needed (a whole-hand block holds tens of millions of filled rows)
    meas = pq.read_table(parquet_path, filters=[("is_measured", "==", True)]).to_pandas()
    by_row = {int(r): g for r, g in meas.groupby("row", sort=False)}
    # an anchor is in contact when the depth field holds measured entries on its row
    in_contact = np.array([int(r) in by_row for r in rows], dtype=bool)

    edges = find_edges(rows, frames, in_contact, anchor_touch, touch_scope == "within_touch")
    in_touch_frame = {int(frames[k]) for k in range(len(rows))
                      if in_contact[k] and (touch_scope != "within_touch" or anchor_touch[k] > 0)}
    records: List[EdgeRecord] = []
    parts, depth_1khz, area_1khz = [], np.full(n_rows, np.nan), np.full(n_rows, np.nan)
    final_touch = base_touch.copy()
    edge_rows = np.zeros(n_rows, dtype=bool)
    for e in edges:
        k, nb = e["k"], e["nb"]
        rec = EdgeRecord(side=e["side"], anchor_row=int(rows[k]), frame=int(frames[k]),
                         touch_id=int(anchor_touch[k]), status=e["reason"] or "projected")
        records.append(rec)
        if e["reason"]:
            continue
        rec.neighbour_row, rec.neighbour_frame = int(rows[nb]), int(frames[nb])
        group = by_row.get(rec.anchor_row)
        if group is None or not len(group):
            rec.status = "no_measured_depths"
            continue
        # the deepest measured depth of each vertex (duplicates kept in the parquet, reduced here)
        vid = group["vertex_id"].to_numpy(np.int64)
        dep = -group["signed_depth_mm"].to_numpy(np.float64)
        uniq, inv = np.unique(vid, return_inverse=True)
        d = np.full(len(uniq), -np.inf)
        np.maximum.at(d, inv, dep)
        d = np.maximum(d, 0.0)
        R = rotation(rec.frame) if callable(rotation) else rotation
        source_kind, v = hand_velocity(
            translations, timestamps, rec.frame, rec.neighbour_frame, rec.side,
            lambda f: f in in_touch_frame, R)
        if v is None:
            rec.status = "no_velocity"
            continue
        rec.velocity_source, rec.speed_mm_s = source_kind, float(np.linalg.norm(v))
        # onset: pressing speed; offset: withdrawing speed (the mirror), both positive in the model
        s = inward[uniq] @ v if rec.side == "onset" else -(inward[uniq] @ v)
        rec.s_values = s
        lo, hi = sorted((rec.anchor_row, rec.neighbour_row))
        gap = np.arange(lo + 1, hi)
        rec.n_gap_rows = len(gap)
        pr = project_edge(rec.side, d, s, float(times[rec.anchor_row]),
                          float(times[rec.neighbour_row]), times[gap],
                          params.min_normal_speed_mm_s, params.unprojectable,
                          params.rescale_if_clamped_share_above)
        rec.rescaled, rec.scale, rec.clamp_share_before = pr.rescaled, pr.scale, pr.clamp_share_before
        rec.t_edge = float(times[rec.anchor_row])
        finite = pr.t_event[np.isfinite(pr.t_event)]
        if len(finite):
            rec.t_extreme = float(finite.min() if rec.side == "onset" else finite.max())
            rec.t_median = float(np.median(finite))
        rec.n_vertices = len(uniq)
        rec.n_clamped = int((pr.vertex_class == CLASS_CLAMPED).sum())
        rec.n_unprojectable = int((pr.vertex_class == CLASS_UNPROJECTABLE).sum())
        rec.delay_fraction = [float(x) for x in pr.delay_fraction[np.isfinite(pr.delay_fraction)]]
        if triangles is None:      # a session without a forearm mesh: no area (left empty)
            area = np.full(len(gap), np.nan)
        else:
            local, tri_area = local_triangles(uniq, triangles, mesh_vertices)
            est_edge = float(tri_area.sum())
            measured_area = area_cells[rec.anchor_row]
            scale = measured_area / est_edge if est_edge > 0 and np.isfinite(measured_area) else 1.0
            rec.area_scale = float(scale)
            area = scale * triangle_area_series(pr, local, tri_area)
        gi, vi = np.nonzero(pr.in_contact)
        if len(gi):
            parts.append(pd.DataFrame({
                "row": gap[gi].astype(np.int32), "vertex_id": uniq[vi].astype(np.int32),
                "signed_depth_mm": -pr.depth_mm[gi, vi], "touch_id": np.int32(rec.touch_id),
                "side": rec.side, "anchor_row": rec.anchor_row}))
        final_touch[gap[np.unique(gi)]] = rec.touch_id   # a row with projected contact is in its touch
        depth_1khz[gap] = pr.depth_mm.max(axis=1) if pr.depth_mm.shape[1] else 0.0
        area_1khz[gap] = area
        edge_rows[gap] = True
        rec.status = "projected"
    if parts:
        edge_table = pd.concat(parts, ignore_index=True)
        edge_table["time_nerve"] = times[edge_table["row"].to_numpy()]
        xyz = mesh_vertices[edge_table["vertex_id"].to_numpy()]
        for c, name in enumerate("xyz"):
            edge_table[name] = xyz[:, c].astype(np.float32)
        edge_table["is_measured"] = False
    else:
        edge_table = pd.DataFrame(columns=["row", "vertex_id", "signed_depth_mm", "touch_id",
                                           "side", "anchor_row", "time_nerve", "x", "y", "z",
                                           "is_measured"])
    final_contact = base_contact.copy()
    final_contact[edge_rows] = 1       # the projected contact is contact: masks by contact_detected keep it
    return {"records": records, "edge_table": edge_table, "depth_1khz": depth_1khz, "contact_detected": final_contact,
            "contact_base": base_contact,
            "area_1khz": area_1khz, "edge_rows": edge_rows, "measured": meas, "times": times,
            "in_valid_touch": final_touch}


def split_csv_line(line: str) -> List[str]:
    """The raw fields of one CSV line (quotes kept, so the fields join back to the same text)."""
    line = line.rstrip("\r\n")
    fields, start, quoted = [], 0, False
    for i, ch in enumerate(line):
        if ch == '"':
            quoted = not quoted
        elif ch == "," and not quoted:
            fields.append(line[start:i])
            start = i + 1
    fields.append(line[start:])
    return fields


def write_projected_block(result: dict, csv_in: Path, parquet_in: Path, csv_out: Path,
                          parquet_out: Path, params: EdgeProjectionParams) -> None:
    """Write the block output with the projected edge rows, streaming (bounded memory).

    The input is a step 6 output or an earlier projection of it: projected rows already in it
    (CSV flag True, parquet ``is_edge_projected``) are replaced, never added to, so a rerun gives
    the same files. The CSV is copied line by line (only edge rows and the flag column change);
    the parquet is copied row group by row group with the edge rows merged in, so ``row`` stays
    sorted. ``csv_out`` and ``parquet_out`` may be the input paths (the files are replaced
    atomically after both have been written).
    """
    edge_rows = result["edge_rows"]
    n_rows = len(edge_rows)
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    tmp_csv = csv_out.with_name(csv_out.name + ".partial")
    with open(csv_in, "rb") as src, open(tmp_csv, "wb") as dst:
        head = src.readline().decode("utf-8")
        header = split_csv_line(head)
        j_depth, j_area = header.index("contact_depth_1khz"), header.index("contact_area_1khz")
        j_flag = header.index(EDGE_FLAG_COL) if EDGE_FLAG_COL in header else None
        j_touch = header.index("in_valid_touch")
        j_contact = header.index(CONTACT_COL)
        stripped = head.rstrip("\r\n")
        dst.write((stripped + ("" if j_flag is not None else f",{EDGE_FLAG_COL}")
                   + head[len(stripped):]).encode("utf-8"))
        r = -1
        for raw in src:
            r += 1
            if r >= n_rows:
                raise ValueError(f"{csv_in.name}: more lines than the {n_rows} rows read")
            line = raw.decode("utf-8")
            end = line[len(line.rstrip("\r\n")):]
            fields = None
            was_projected = False
            if j_flag is not None:
                fields = split_csv_line(line)
                was_projected = fields[j_flag] == "True"
            if edge_rows[r] or was_projected:
                fields = fields if fields is not None else split_csv_line(line)
                if not was_projected and (fields[j_depth] != "" or fields[j_area] != ""):
                    raise ValueError(f"{csv_in.name}: row {r}: a feature cell of an edge row is "
                                     "not empty")
                if edge_rows[r]:
                    fields[j_depth] = repr(float(result["depth_1khz"][r]))
                    area = float(result["area_1khz"][r])
                    fields[j_area] = repr(area) if np.isfinite(area) else ""
                else:       # projected by an earlier run, no edge row now: back to what step 6 wrote
                    fields[j_depth] = fields[j_area] = ""
                fields[j_touch] = str(int(result["in_valid_touch"][r]))
                fields[j_contact] = str(int(result["contact_detected"][r]))
                flag = "True" if edge_rows[r] else "False"
                if j_flag is not None:
                    fields[j_flag] = flag
                    body = ",".join(fields)
                else:
                    body = ",".join(fields) + "," + flag
            elif j_flag is not None:
                body = line.rstrip("\r\n")
            else:
                body = line.rstrip("\r\n") + ",False"
            dst.write((body + end).encode("utf-8"))
        if r + 1 != n_rows:
            raise ValueError(f"{csv_in.name}: {r + 1} lines for {n_rows} rows")

    pf = pq.ParquetFile(parquet_in)
    meta = {k.decode(): v.decode() for k, v in (pf.schema_arrow.metadata or {}).items() if k != b"pandas"}
    meta["schema_version"] = EDGE_SCHEMA_VERSION
    meta["param_edge_projection_min_normal_speed_mm_s"] = str(params.min_normal_speed_mm_s)
    meta["param_edge_projection_unprojectable"] = params.unprojectable
    meta["param_edge_projection_rescale_if_clamped_share_above"] = str(params.rescale_if_clamped_share_above)
    had_flag = EDGE_FLAG_INDEX_NAME in pf.schema_arrow.names
    schema = pa.schema(list(pf.schema_arrow.remove_metadata()) +
                       ([] if had_flag else [pa.field("is_edge_projected", pa.bool_())])).with_metadata(meta)
    cols = [f.name for f in pf.schema_arrow if f.name != "is_edge_projected"]
    dtypes = {"row": np.int32, "time_nerve": np.float64, "x": np.float32, "y": np.float32,
              "z": np.float32, "signed_depth_mm": np.float64, "vertex_id": np.int32,
              "is_measured": bool, "touch_id": np.int32}
    edge = result["edge_table"].sort_values("row", kind="stable").reset_index(drop=True)
    edge = edge[cols].astype(dtypes)
    edge["is_edge_projected"] = True
    edge_row = edge["row"].to_numpy()
    tmp_pq = parquet_out.with_name(parquet_out.name + ".partial")
    done = 0
    with pq.ParquetWriter(tmp_pq, schema, compression="zstd") as writer:
        for g in range(pf.num_row_groups):
            group = pf.read_row_group(g).to_pandas()
            if had_flag:
                group = group[~group["is_edge_projected"]]      # drop an earlier projection
            group = group[cols].astype(dtypes)
            group["is_edge_projected"] = False
            last = g == pf.num_row_groups - 1
            upto = len(edge) if last else int(np.searchsorted(edge_row, group["row"].max(), side="right"))
            part = edge.iloc[done:upto]
            done = upto
            if len(part):
                group = pd.concat([group, part], ignore_index=True)
                group = group.sort_values("row", kind="stable").reset_index(drop=True)
            writer.write_table(pa.Table.from_pandas(group, schema=schema, preserve_index=False))
        if pf.num_row_groups == 0 and len(edge):
            writer.write_table(pa.Table.from_pandas(edge, schema=schema, preserve_index=False))
    pf.close()          # Windows cannot replace a file that is still open
    os.replace(tmp_csv, csv_out)
    os.replace(tmp_pq, parquet_out)


EDGE_FLAG_INDEX_NAME = "is_edge_projected"


def summarise_edges(records: List[EdgeRecord], result: dict) -> dict:
    """The counts of a block's projection, for its report."""
    status: Dict[str, int] = {}
    for rec in records:
        status[rec.status] = status.get(rec.status, 0) + 1
    projected = [rec for rec in records if rec.status == "projected"]
    table = result["edge_table"]
    return {
        "edges": len(records),
        "edges_by_status": status,
        "edges_projected": len(projected),
        "edges_rescaled": sum(rec.rescaled for rec in projected),
        "vertices_clamped": sum(rec.n_clamped for rec in projected),
        "vertices_unprojectable": sum(rec.n_unprojectable for rec in projected),
        "edge_rows": int(result["edge_rows"].sum()),
        "contact_detected_set": int((result["contact_detected"] != result["contact_base"]).sum()),
        "edge_rows_without_projected_entries": int(result["edge_rows"].sum()) - int(
            np.unique(table["row"]).size),
        "projected_entries": int(len(table)),
    }
