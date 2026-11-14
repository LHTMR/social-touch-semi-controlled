"""Phase 3 verification of the 1 kHz contact feature columns (plan contact-features-1khz).

For each block of a session, compares the recomputed ``blocks_contact_interpolated/``
outputs with the stage input (``blocks_rf_centered/``) and the pre-1 kHz backup
(``3_merged/<session>_backup_pre_1khz_20261002/``):

  A. byte prefix: each new CSV line minus its last 5 fields == the backup line
     (header included, terminators included), and minus its last 7 fields ==
     the input line;
  B. anchor copy: on anchors inside the nerve span, ``<f>_1khz`` text == ``<f>`` text;
  C. coverage: rows with a non-empty ``_1khz`` cell that are not anchors-in-span
     == rows flagged ``contact_points_is_interpolated`` (all 5 columns), and
     every other row (anchors outside the span included) is empty;
  D. linear values recomputed independently from the bracketing anchor rows
     (r0 = previous, r1 = next ``frame_index`` row, t = (r - r0)/(r1 - r0)),
     max relative error <= 1e-9; each run of flagged rows is a whole gap;
  E. no overshoot: every filled value within [min(a, b), max(a, b)] (+/- 4 ulp);
  F. location off-surface: distance from the filled-row ``contact_location_*_1khz``
     (and, as a baseline, the anchors' 30 Hz location) to the nearest vertex of
     ``forearm_rf_centered/<session>_forearm.ply``;
  G. report section ``contact_features_1khz`` counts consistent with the CSV;
  H. morph unaffected: report gap counts and row counts == backup report; the
     interpolated parquet and the measured sidecar equal the backup (sha256, or
     batch-wise content if the bytes differ).

With ``--aggregate``: the aggregated session CSV carries the 5 columns, their
values equal the block CSVs' (round-trip parse, NaN == NaN), every other column
equals the backup aggregated CSV as text, and the aggregated parquet equals the
backup.

Usage (worktree code on the path for ``nerve_recorded_span`` / ``load_forearm_vertices``):
    PYTHONIOENCODING=utf-8 PYTHONPATH="<wt>/code/src" python verify_1khz.py \
        --session 2022-06-14_ST13-01 [--blocks 01] [--aggregate] [--json out.json]
Exit code 1 if any check fails; prints ``VERIFY_RESULT {...}``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

from postprocessing.contact_interpolation.interpolation_rules import nerve_recorded_span
from postprocessing.contact_interpolation.surface_morph import load_forearm_vertices

DATA_ROOT = Path(r"F:/liu-onedrive-nospecial-carac/_Teams/Social touch Kinect MNG/02_data/semi-controlled")
BACKUP_SUFFIX = "_backup_pre_1khz_20261002"
SOURCES = ("contact_area", "contact_depth", "contact_location_x", "contact_location_y",
           "contact_location_z")
NEW = tuple(f"{s}_1khz" for s in SOURCES)
LOC_NEW = NEW[2:]
LOC_SRC = SOURCES[2:]
FLAG = "contact_points_is_interpolated"
REL_TOL = 1e-9
OFF_SURFACE_FINDING_MM = 15.0


class Checks:
    def __init__(self):
        self.failures: list[str] = []

    def require(self, ok: bool, message: str) -> None:
        if not ok:
            self.failures.append(message)
            print(f"  FAIL: {message}", flush=True)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parquet_equal(new: Path, old: Path) -> dict:
    """``{"rows": n, "how": "sha256"|"content", "equal": bool}``."""
    new_file, old_file = pq.ParquetFile(new), pq.ParquetFile(old)
    out = {"rows_new": new_file.metadata.num_rows, "rows_old": old_file.metadata.num_rows}
    if sha256(new) == sha256(old):
        return {**out, "how": "sha256", "equal": True}
    equal = (out["rows_new"] == out["rows_old"]
             and new_file.schema_arrow.remove_metadata().equals(old_file.schema_arrow.remove_metadata())
             and new_file.schema_arrow.metadata == old_file.schema_arrow.metadata)
    if equal:
        for a, b in zip(new_file.iter_batches(batch_size=2_000_000),
                        old_file.iter_batches(batch_size=2_000_000)):
            if not a.equals(b):
                equal = False
                break
    return {**out, "how": "content", "equal": bool(equal)}


def split_lines(path: Path) -> list[str]:
    return path.read_bytes().decode("utf-8").splitlines(keepends=True)


def body_and_end(line: str) -> tuple[str, str]:
    body = line.rstrip("\r\n")
    return body, line[len(body):]


def check_prefix(new_csv: Path, old_csv: Path, input_csv: Path, checks: Checks) -> None:
    new_lines, old_lines, in_lines = split_lines(new_csv), split_lines(old_csv), split_lines(input_csv)
    checks.require(len(new_lines) == len(old_lines) == len(in_lines),
                   f"{new_csv.name}: line counts new {len(new_lines)} old {len(old_lines)} "
                   f"input {len(in_lines)}")
    bad_old = bad_in = 0
    first = None
    for i, (n, o, s) in enumerate(zip(new_lines, old_lines, in_lines)):
        nb, ne = body_and_end(n)
        ob, oe = body_and_end(o)
        sb, se = body_and_end(s)
        if nb.rsplit(",", 5)[0] != ob or ne != oe:
            bad_old += 1
            first = first if first is not None else i
        if nb.rsplit(",", 7)[0] != sb or ne != se:
            bad_in += 1
            first = first if first is not None else i
    checks.require(bad_old == 0, f"{new_csv.name}: {bad_old} line(s) differ from the backup "
                                 f"after removing 5 fields (first line {first})")
    checks.require(bad_in == 0, f"{new_csv.name}: {bad_in} line(s) differ from the input "
                                f"after removing 7 fields (first line {first})")
    header = new_lines[0].rstrip("\r\n").split(",")
    checks.require(header[-7:] == [FLAG, "in_valid_touch", *NEW],
                   f"{new_csv.name}: header tail {header[-7:]}")


def verify_block(session: str, csv_name: str, tree: cKDTree, checks: Checks) -> dict:
    sdir = DATA_ROOT / "3_merged" / session
    bdir = DATA_ROOT / "3_merged" / f"{session}{BACKUP_SUFFIX}"
    new_csv = sdir / "blocks_contact_interpolated" / csv_name
    old_csv = bdir / "blocks_contact_interpolated" / csv_name
    input_csv = sdir / "blocks_rf_centered" / csv_name
    print(f"- {csv_name}", flush=True)
    check_prefix(new_csv, old_csv, input_csv, checks)

    cells = pd.read_csv(new_csv, usecols=["frame_index", "time_nerve", FLAG, "in_valid_touch", *SOURCES, *NEW],
                        dtype=str, na_filter=False, low_memory=False)
    n = len(cells)
    touch = cells["in_valid_touch"].astype(np.int64).to_numpy()
    times = pd.to_numeric(cells["time_nerve"].replace("", np.nan)).to_numpy(np.float64)
    start, stop = nerve_recorded_span(times, csv_name)
    frame_rows = np.flatnonzero(cells["frame_index"].to_numpy(object) != "")
    in_span = (frame_rows >= start) & (frame_rows < stop)
    anchors = frame_rows[in_span]
    outside = frame_rows[~in_span]
    is_anchor = np.zeros(n, bool)
    is_anchor[anchors] = True
    flag_text = cells[FLAG].to_numpy(object)
    checks.require(set(np.unique(flag_text)) <= {"True", "False"},
                   f"{csv_name}: {FLAG} values {set(np.unique(flag_text))}")
    flagged = flag_text == "True"
    checks.require(not (flagged & is_anchor).any(), f"{csv_name}: an anchor is flagged")

    src = cells[list(SOURCES)].to_numpy(object)
    new = cells[list(NEW)].to_numpy(object)
    # B. anchor copy
    mism = (new[anchors] != src[anchors]).any(axis=1)
    checks.require(not mism.any(), f"{csv_name}: {int(mism.sum())} anchor(s) whose _1khz text "
                                   f"differs from the 30 Hz text (first row "
                                   f"{int(anchors[mism][0]) if mism.any() else -1})")
    # C. coverage
    nonempty = new != ""
    for j, name in enumerate(NEW):
        off = nonempty[:, j] & ~is_anchor
        checks.require(np.array_equal(off, flagged),
                       f"{csv_name}: {name}: non-anchor non-empty rows ({int(off.sum())}) != "
                       f"flagged rows ({int(flagged.sum())})")
    checks.require(not nonempty[outside].any(),
                   f"{csv_name}: an anchor outside the nerve span has a _1khz value")

    # D/E. independent linear recompute
    values = np.full(new.shape, np.nan)
    for (i, j), text in np.ndenumerate(new):
        if text != "" and (flagged[i] or is_anchor[i]):
            values[i, j] = float(text)
    filled_rows = np.flatnonzero(flagged)
    max_rel = 0.0
    overshoot = 0
    whole_gaps = True
    n_gaps = 0
    if filled_rows.size:
        pos = np.searchsorted(frame_rows, filled_rows)  # index of next frame row
        checks.require((pos > 0).all() and (pos < len(frame_rows)).all(),
                       f"{csv_name}: a filled row has no bracketing anchor")
        r0 = frame_rows[pos - 1]
        r1 = frame_rows[pos]
        checks.require(bool(is_anchor[r0].all() and is_anchor[r1].all()),
                       f"{csv_name}: a filled row is bracketed by an anchor outside the span")
        # every row strictly between r0 and r1 is flagged: count per gap
        gap_keys, counts = np.unique(r0, return_counts=True)
        r1_of = dict(zip(r0.tolist(), r1.tolist()))
        n_gaps = len(gap_keys)
        whole_gaps = all(c == r1_of[k] - k - 1 for k, c in zip(gap_keys.tolist(), counts.tolist()))
        checks.require(whole_gaps, f"{csv_name}: a run of flagged rows is not a whole gap")
        src_vals = np.full(src.shape, np.nan)
        uniq = np.unique(np.concatenate([r0, r1]))
        parsed = np.array([[float(t) if t != "" else np.nan for t in row] for row in src[uniq]])
        src_vals[uniq] = parsed
        a = src_vals[r0]
        b = src_vals[r1]
        checks.require(np.isfinite(a).all() and np.isfinite(b).all(),
                       f"{csv_name}: a filled gap has a NaN anchor value")
        t = ((filled_rows - r0) / (r1 - r0))[:, None]
        expected = (1.0 - t) * a + t * b
        got = values[filled_rows]
        checks.require(np.isfinite(got).all(), f"{csv_name}: a filled value is not finite")
        scale = np.maximum(np.maximum(np.abs(a), np.abs(b)), 1e-300)
        rel = np.abs(got - expected) / scale
        max_rel = float(np.nanmax(rel)) if rel.size else 0.0
        checks.require(max_rel <= REL_TOL, f"{csv_name}: max relative error {max_rel:.3e}")
        lo = np.minimum(a, b)
        hi = np.maximum(a, b)
        slack = 4 * np.finfo(np.float64).eps * scale
        over = (got < lo - slack) | (got > hi + slack)
        overshoot = int(over.sum())
        checks.require(overshoot == 0, f"{csv_name}: {overshoot} filled value(s) outside the anchor range")

    # F. off-surface distances
    filled_loc = values[filled_rows][:, 2:5] if filled_rows.size else np.empty((0, 3))
    d_filled = tree.query(filled_loc)[0] if len(filled_loc) else np.empty(0)
    anchor_loc = values[anchors][:, 2:5]
    anchor_loc = anchor_loc[np.isfinite(anchor_loc).all(axis=1)]
    d_anchor = tree.query(anchor_loc)[0] if len(anchor_loc) else np.empty(0)

    # G. report section
    report_path = new_csv.with_name(f"{new_csv.stem}_interpolation_report.json")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    section = report.get("contact_features_1khz")
    checks.require(section is not None, f"{csv_name}: report has no contact_features_1khz")
    counts_csv = {}
    for j, name in enumerate(NEW):
        anchor_nonempty = int(nonempty[anchors, j].sum())
        counts_csv[name] = {"anchor": anchor_nonempty,
                            "anchor_nan": int(len(anchors) - anchor_nonempty),
                            "filled": int(flagged.sum()),
                            "nan": int(n - anchor_nonempty - flagged.sum())}
    if section is not None:
        checks.require(section.get("rows") == counts_csv,
                       f"{csv_name}: report counts {section.get('rows')} != CSV {counts_csv}")
        checks.require(section.get("columns") == list(NEW) and section.get("source_columns") == list(SOURCES),
                       f"{csv_name}: report column lists")
    # H. morph unaffected
    old_report = json.loads((bdir / "blocks_contact_interpolated" / report_path.name).read_text(encoding="utf-8"))
    for key in ("gap_counts", "n_rows", "n_anchor_rows", "n_rows_interpolated", "n_rows_in_valid_touch",
                "interpolated_depth_field_rows", "contact_mode", "params", "forearm_vertex_count"):
        checks.require(report.get(key) == old_report.get(key),
                       f"{csv_name}: report {key} {report.get(key)} != backup {old_report.get(key)}")
    checks.require(report["n_rows_interpolated"] == int(flagged.sum()),
                   f"{csv_name}: report n_rows_interpolated != flagged rows")
    stem = csv_name.replace("_merged_data_pca-xyz.csv", "")
    pq_new = sdir / "blocks_contact_interpolated" / f"{stem}_contact_depth_field_interpolated_pca-xyz.parquet"
    pq_old = bdir / "blocks_contact_interpolated" / pq_new.name
    pq_cmp = parquet_equal(pq_new, pq_old)
    checks.require(pq_cmp["equal"], f"{csv_name}: interpolated parquet differs from backup {pq_cmp}")
    side_new = sdir / "blocks_contact_interpolated" / f"{stem}_contact_depth_field_pca-xyz.parquet"
    side_old = bdir / "blocks_contact_interpolated" / side_new.name
    checks.require(sha256(side_new) == sha256(side_old), f"{csv_name}: measured sidecar differs from backup")

    return {
        "block": csv_name, "n_rows": n, "n_anchors_in_span": int(len(anchors)),
        "n_anchors_outside_span": int(len(outside)), "n_filled": int(flagged.sum()), "n_gaps": n_gaps,
        "counts": counts_csv, "max_rel_err": max_rel, "overshoot": overshoot,
        "parquet": pq_cmp, "runtime_s": report.get("runtime_s"), "old_runtime_s": old_report.get("runtime_s"),
        "d_filled": d_filled, "d_anchor": d_anchor,
        "filled_rows": filled_rows, "touch_of_filled": touch[filled_rows],
    }


def verify_aggregate(session: str, csv_names: list, checks: Checks) -> dict:
    sdir = DATA_ROOT / "3_merged" / session
    bdir = DATA_ROOT / "3_merged" / f"{session}{BACKUP_SUFFIX}"
    agg = sdir / f"{session}_semicontrolled_aggregated_session.csv"
    agg_old = bdir / agg.name
    print(f"- aggregate {agg.name}", flush=True)
    header = pd.read_csv(agg, nrows=0).columns.tolist()
    header_old = pd.read_csv(agg_old, nrows=0).columns.tolist()
    checks.require(all(c in header for c in NEW), f"aggregate lacks {[c for c in NEW if c not in header]}")
    checks.require([c for c in header if c not in NEW] == header_old,
                   "aggregate columns (minus the 5) differ from the backup aggregate")
    # values vs blocks. aggregate_session reads the blocks with pandas' default
    # float parser (not round_trip), which may be off by 1-2 ulp from the
    # correctly rounded value; it then writes repr. Pre-existing behaviour, the
    # 30 Hz columns of the backup aggregate show the same. So: exact equality
    # against the blocks parsed the aggregator's way, and a relative bound
    # against the correctly rounded block values.
    block_default, block_rt = [], []
    for name in csv_names:
        path = sdir / "blocks_contact_interpolated" / name
        block_default.append(pd.read_csv(path, usecols=list(NEW), low_memory=False)[list(NEW)]
                             .to_numpy(np.float64))
        block_rt.append(pd.read_csv(path, usecols=list(NEW), float_precision="round_trip",
                                    low_memory=False)[list(NEW)].to_numpy(np.float64))
    block_default = np.concatenate(block_default)
    block_rt = np.concatenate(block_rt)
    agg_vals = pd.read_csv(agg, usecols=list(NEW) + list(SOURCES) + ["frame_index"],
                           float_precision="round_trip", low_memory=False)
    checks.require(len(agg_vals) == len(block_rt), f"aggregate rows {len(agg_vals)} != blocks {len(block_rt)}")
    av = agg_vals[list(NEW)].to_numpy(np.float64)
    same = (av == block_default) | (np.isnan(av) & np.isnan(block_default))
    checks.require(bool(same.all()), f"aggregate _1khz values differ from the blocks (aggregator's "
                                     f"parser) on {int((~same).sum())} cells")
    nan_same = np.isnan(av) == np.isnan(block_rt)
    checks.require(bool(nan_same.all()), "aggregate _1khz NaN pattern differs from the blocks")
    fin = ~np.isnan(av)
    rel_rt = np.abs(av[fin] - block_rt[fin]) / np.maximum(np.abs(block_rt[fin]), 1e-300)
    max_rel_rt = float(rel_rt.max()) if rel_rt.size else 0.0
    n_ulp_cells = int((av[fin] != block_rt[fin]).sum())
    checks.require(max_rel_rt <= REL_TOL, f"aggregate vs round-trip block values: max rel {max_rel_rt:.3e}")
    # anchor copy on the aggregate (finite _1khz on a frame row => equals source)
    sv = agg_vals[list(SOURCES)].to_numpy(np.float64)
    frame = agg_vals["frame_index"].notna().to_numpy()
    has = ~np.isnan(av) & frame[:, None]
    checks.require(bool((av[has] == sv[has]).all()), "aggregate: anchor _1khz != 30 Hz value")
    # other columns as text vs backup, chunk-wise
    keep = header_old
    n_diff_cells = 0
    rows = 0
    reader_new = pd.read_csv(agg, usecols=keep, dtype=str, na_filter=False, chunksize=300_000, low_memory=False)
    reader_old = pd.read_csv(agg_old, usecols=keep, dtype=str, na_filter=False, chunksize=300_000, low_memory=False)
    for cn, co in zip(reader_new, reader_old):
        cn = cn[keep]
        co = co[keep]
        if cn.shape != co.shape:
            n_diff_cells += 1
            break
        n_diff_cells += int((cn.to_numpy() != co.to_numpy()).sum())
        rows += len(cn)
    checks.require(n_diff_cells == 0, f"aggregate: {n_diff_cells} original cell(s) differ from the backup (text)")
    pq_name = f"{session}_semicontrolled_aggregated_contact_depth_field_interpolated.parquet"
    pq_cmp = parquet_equal(sdir / pq_name, bdir / pq_name)
    checks.require(pq_cmp["equal"], f"aggregate parquet differs from backup {pq_cmp}")
    return {"rows": int(len(agg_vals)), "text_rows_compared": rows, "parquet": pq_cmp,
            "cells_off_by_ulps_vs_round_trip": n_ulp_cells, "max_rel_vs_round_trip": max_rel_rt,
            "n_filled": {c: int((~np.isnan(av[:, j])).sum()) for j, c in enumerate(NEW)}}


def stats(d: np.ndarray) -> dict:
    if d.size == 0:
        return {"n": 0, "median": None, "p99": None, "max": None}
    return {"n": int(d.size), "median": float(np.median(d)), "p99": float(np.percentile(d, 99)),
            "max": float(d.max())}


def main() -> int:
    global BACKUP_SUFFIX
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", required=True)
    parser.add_argument("--blocks", nargs="*", default=None)
    parser.add_argument("--aggregate", action="store_true")
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument("--backup-suffix", default=BACKUP_SUFFIX,
                        help="sibling backup folder suffix (default %(default)s)")
    args = parser.parse_args()
    BACKUP_SUFFIX = args.backup_suffix
    session = args.session
    sdir = DATA_ROOT / "3_merged" / session
    csv_names = sorted(p.name for p in (sdir / "blocks_rf_centered").glob(
        f"{session}_semicontrolled_block-order-*_merged_data_pca-xyz.csv"))
    selected = csv_names
    if args.blocks:
        selected = [c for c in csv_names if any(f"block-order-{b}_" in c for b in args.blocks)]
    vertices = load_forearm_vertices(sdir / "forearm_rf_centered" / f"{session}_forearm.ply")
    tree = cKDTree(vertices)
    checks = Checks()
    blocks = [verify_block(session, name, tree, checks) for name in selected]
    d_filled = np.concatenate([b["d_filled"] for b in blocks]) if blocks else np.empty(0)
    d_anchor = np.concatenate([b["d_anchor"] for b in blocks]) if blocks else np.empty(0)
    over = [(b["block"].split("_semicontrolled_")[1][:14], int(r), int(tid), round(float(d), 2))
            for b in blocks
            for r, tid, d in zip(b["filled_rows"], b["touch_of_filled"], b["d_filled"])
            if d > OFF_SURFACE_FINDING_MM]
    over_touches = sorted({(blk, tid) for blk, _, tid, _ in over})
    result = {
        "session": session, "blocks": len(blocks),
        "n_rows": sum(b["n_rows"] for b in blocks),
        "n_anchors_in_span": sum(b["n_anchors_in_span"] for b in blocks),
        "n_anchors_outside_span": sum(b["n_anchors_outside_span"] for b in blocks),
        "n_filled": sum(b["n_filled"] for b in blocks),
        "n_gaps": sum(b["n_gaps"] for b in blocks),
        "per_column": {c: {k: sum(b["counts"][c][k] for b in blocks)
                           for k in ("anchor", "anchor_nan", "filled", "nan")} for c in NEW},
        "max_rel_err": max((b["max_rel_err"] for b in blocks), default=0.0),
        "overshoot": sum(b["overshoot"] for b in blocks),
        "off_surface_filled_mm": stats(d_filled),
        "off_surface_anchor_mm": stats(d_anchor),
        "n_filled_over_15mm": len(over),
        "over_15mm_touches": over_touches,
        "over_15mm_worst": sorted(over, key=lambda x: -x[3])[:10],
        "stage_runtime_s_new": sum(b["runtime_s"] or 0 for b in blocks),
        "stage_runtime_s_old": sum(b["old_runtime_s"] or 0 for b in blocks),
        "parquets": [b["parquet"]["how"] for b in blocks],
    }
    if args.aggregate:
        if args.blocks:
            raise ValueError("--aggregate needs all blocks")
        result["aggregate"] = verify_aggregate(session, csv_names, checks)
    result["failures"] = checks.failures
    result["ok"] = not checks.failures
    text = json.dumps(result, indent=1)
    if args.json:
        args.json.write_text(text, encoding="utf-8")
    print("VERIFY_RESULT " + json.dumps(result), flush=True)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
