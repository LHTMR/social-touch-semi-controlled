"""Phase 0 spike of plan contact-features-1khz (scratch record, not pipeline code).

Reproduces, with plain numpy/scipy, the planned session triangulation (deviation
D1: Delaunay in dedup-frame XY, 3D areas in RF-centred coordinates) and the
3-vertex area rule on the existing ``blocks_contact_interpolated/`` outputs.
Read-only on pipeline data. Writes PNGs and ``phase0_metrics.json`` beside the
findings note.

Run with the ``social-touch`` conda env:
    D:/Programming/anaconda3/envs/social-touch/python.exe phase0_spike.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from matplotlib.collections import PolyCollection
from plyfile import PlyData
from scipy.spatial import ConvexHull, Delaunay, cKDTree
from scipy.spatial import QhullError

# ---------------------------------------------------------------- configuration
DATA_ROOT = Path(r"F:/liu-onedrive-nospecial-carac/_Teams/Social touch Kinect MNG/02_data/semi-controlled")
# (session, snapshot kind). Kind from 2_processed/kinect/<s>/forearm_pointclouds/
# *_registration_transforms.json: absent -> single snapshot, else n transforms.
SESSIONS = [("2022-06-22_ST18-01", "single"), ("2022-06-14_ST13-01", "multi")]
CANDIDATE_FACTORS = [2.0, 2.5, 3.0, 4.0, float("inf")]
CHOSEN_FACTOR = float(sys.argv[1]) if len(sys.argv) > 1 else 3.0
RIGID_TOL_MM = 0.2
ROW_CHUNK = 4000
OUT_DIR = Path(__file__).resolve().parent.parent
SESSION_COLOURS = {"single": "#E69F00", "multi": "#0072B2"}  # Okabe-Ito


def load_xyz(ply: Path) -> np.ndarray:
    v = PlyData.read(str(ply))["vertex"]
    return np.column_stack([v["x"], v["y"], v["z"]]).astype(np.float64)


def kabsch_residual(src: np.ndarray, dst: np.ndarray) -> tuple[float, int]:
    cs, cd = src.mean(0), dst.mean(0)
    h = (src - cs).T @ (dst - cd)
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    r = vt.T @ np.diag([1, 1, d]) @ u.T
    res = np.linalg.norm((src - cs) @ r.T + cd - dst, axis=1)
    return float(res.max()), int(res.argmax())


def triangulate(session_dir: Path) -> dict:
    ded_ply = session_dir / "forearm_deduped" / f"{session_dir.name}_forearm.ply"
    rf_ply = session_dir / "forearm_rf_centered" / f"{session_dir.name}_forearm.ply"
    meta = json.loads((session_dir / "forearm_deduped" / f"{session_dir.name}_forearm_dedup_metadata.json").read_text())
    ded, rf = load_xyz(ded_ply), load_xyz(rf_ply)
    if not (len(ded) == len(rf) == meta["n_vertices_deduped"]):
        raise ValueError(f"vertex counts differ: dedup {len(ded)}, rf {len(rf)}, meta {meta['n_vertices_deduped']}")
    resid, worst = kabsch_residual(ded, rf)
    if resid > RIGID_TOL_MM:
        raise ValueError(f"Kabsch residual {resid:.4f} mm > {RIGID_TOL_MM} (vertex {worst})")
    xy = ded[:, :2]
    nn = cKDTree(xy).query(xy, k=2)[0][:, 1]
    min_sep = float(nn.min())
    if min_sep <= meta["dedup_epsilon"]:
        raise ValueError(f"dedup XY not single-valued: min sep {min_sep} <= eps {meta['dedup_epsilon']}")
    tri = Delaunay(xy)
    if len(tri.coplanar):
        raise ValueError(f"{len(tri.coplanar)} unused (coplanar) points")
    t = tri.simplices.astype(np.int64)
    edges = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [0, 2]]]), axis=1)
    uedges = np.unique(edges, axis=0)
    elen = np.linalg.norm(xy[uedges[:, 0]] - xy[uedges[:, 1]], axis=1)
    median_edge = float(np.median(elen))
    tri_max_edge = np.max(np.stack([np.linalg.norm(xy[t[:, a]] - xy[t[:, b]], axis=1)
                                    for a, b in ((0, 1), (1, 2), (0, 2))]), axis=0)
    v0, v1, v2 = rf[t[:, 0]], rf[t[:, 1]], rf[t[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    # D1 premise check: do RF-centred XY orientations disagree with dedup XY ones?
    def orient(p):
        a, b, c = p[t[:, 0], :2], p[t[:, 1], :2], p[t[:, 2], :2]
        return np.sign((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
    # count against the majority, so a global mirror of the XY projection is not a fold
    disagree = int(np.sum(orient(ded) != orient(rf)))
    flips = min(disagree, len(t) - disagree)
    rf_nn = cKDTree(rf[:, :2]).query(rf[:, :2], k=2)[0][:, 1]
    return dict(ded=ded, rf=rf, tri=t, edge_len=elen, median_edge=median_edge,
                tri_ratio=tri_max_edge / median_edge, area=area, n=len(ded),
                eps=meta["dedup_epsilon"], diag=dict(
                    n_vertices=len(ded), n_triangles_raw=int(len(t)), median_edge_xy_mm=median_edge,
                    max_edge_xy_mm=float(elen.max()), min_xy_separation_dedup_mm=min_sep,
                    min_xy_separation_rf_mm=float(rf_nn.min()), dedup_epsilon=meta["dedup_epsilon"],
                    kabsch_residual_mm=resid, rf_xy_orientation_flips=flips,
                    rf_xy_pairs_closer_than_eps=int(np.sum(rf_nn <= meta["dedup_epsilon"])),
                    dropped_by_factor={str(f): int(np.sum(tri_max_edge / median_edge > f))
                                       for f in CANDIDATE_FACTORS}))


def block_features(parquet: Path, csv: Path, geo: dict, keep_masks: dict) -> dict:
    tab = pq.read_table(parquet, columns=["row", "vertex_id", "signed_depth_mm", "is_measured"])
    meta = tab.schema.metadata
    if int(meta[b"reference_ply_vertex_count"]) != geo["n"]:
        raise ValueError(f"{parquet.name}: vertex count mismatch")
    if float(meta[b"dedup_epsilon"]) != geo["eps"] or meta[b"units"] != b"mm":
        raise ValueError(f"{parquet.name}: epsilon/units mismatch")
    row = tab["row"].to_numpy().astype(np.int64)
    vid = tab["vertex_id"].to_numpy().astype(np.int64)
    dep = tab["signed_depth_mm"].to_numpy()
    if np.any(np.diff(row) < 0):
        order = np.argsort(row, kind="stable")
        row, vid, dep = row[order], vid[order], dep[order]
    urows, starts = np.unique(row, return_index=True)
    depth = np.maximum.reduceat(np.abs(dep), starts)
    n, t = geo["n"], geo["tri"]
    factors = list(keep_masks)
    area = {f: np.empty(len(urows)) for f in factors}
    cover = {f: np.empty(len(urows)) for f in factors}
    n_distinct = np.empty(len(urows), dtype=np.int64)
    ridx = np.searchsorted(urows, row)
    for c0 in range(0, len(urows), ROW_CHUNK):
        c1 = min(c0 + ROW_CHUNK, len(urows))
        e0, e1 = (starts[c0], starts[c1] if c1 < len(urows) else len(row))
        m = np.zeros((c1 - c0, n), dtype=bool)
        m[ridx[e0:e1] - c0, vid[e0:e1]] = True
        n_distinct[c0:c1] = m.sum(1)
        complete = m[:, t[:, 0]] & m[:, t[:, 1]] & m[:, t[:, 2]]
        for f in factors:
            ck = complete & keep_masks[f]
            area[f][c0:c1] = ck @ geo["area"]
            covered = np.zeros_like(m)
            r_i, t_i = np.nonzero(ck)
            for k in range(3):
                covered[r_i, t[t_i, k]] = True
            cover[f][c0:c1] = covered.sum(1) / n_distinct[c0:c1]
    df = pd.read_csv(csv, usecols=["frame_index", "contact_area", "contact_depth",
                                   "contact_points_is_interpolated"], float_precision="round_trip")
    return dict(rows=urows, area=area, cover=cover, depth=depth, n_distinct=n_distinct, csv=df,
                row=row, vid=vid, starts=starts)


def hull_area_xy(xy: np.ndarray) -> float:
    if len(xy) < 3:
        return 0.0
    try:
        return float(ConvexHull(xy).volume)
    except QhullError:
        return 0.0


def analyse_session(session: str, kind: str) -> dict:
    sdir = DATA_ROOT / "3_merged" / session
    geo = triangulate(sdir)
    keep = {f: geo["tri_ratio"] <= f for f in CANDIDATE_FACTORS}
    ratios = {f: [] for f in CANDIDATE_FACTORS}
    dips = {f: [] for f in CANDIDATE_FACTORS}
    dips_zero_den = {f: 0 for f in CANDIDATE_FACTORS}
    cover_anchor = {f: [] for f in CANDIDATE_FACTORS}
    anchor_area, filled_area, depth_eq, depth_n, n_gaps = [], [], 0, 0, 0
    depth_absdiff, depth_reldiff, diag_rows = [], [], []
    nd_filled, nd_anchor = [], []
    blocks = sorted((sdir / "blocks_contact_interpolated").glob("*_contact_depth_field_interpolated_pca-xyz.parquet"))
    for pqf in blocks:
        csv = pqf.with_name(pqf.name.replace("_contact_depth_field_interpolated_pca-xyz.parquet",
                                             "_merged_data_pca-xyz.csv"))
        b = block_features(pqf, csv, geo, keep)
        df = b["csv"]
        nrows = len(df)
        is_anchor = df["frame_index"].notna().to_numpy()
        interp = df["contact_points_is_interpolated"].astype(str).str.lower().eq("true").to_numpy()
        has = np.zeros(nrows, bool)
        has[b["rows"]] = True
        if not np.all(has[interp]):
            raise ValueError(f"{pqf.name}: interpolated row without entries")
        if np.any(has & ~is_anchor & ~interp):
            raise ValueError(f"{pqf.name}: entries on a row neither anchor nor interpolated")
        full = {f: np.full(nrows, np.nan) for f in CANDIDATE_FACTORS}
        for f in CANDIDATE_FACTORS:
            full[f][b["rows"]] = b["area"][f]
        a_rows = np.flatnonzero(is_anchor & has)
        pos = np.searchsorted(b["rows"], a_rows)
        ca = df["contact_area"].to_numpy()[a_rows]
        cd = df["contact_depth"].to_numpy()[a_rows]
        depth_n += len(a_rows)
        depth_eq += int(np.sum(b["depth"][pos] == cd))
        depth_absdiff.extend(np.abs(b["depth"][pos] - cd).tolist())
        depth_reldiff.extend((np.abs(b["depth"][pos] - cd) / np.abs(cd)).tolist())
        ends = np.append(b["starts"][1:], len(b["row"]))
        for k, p_ in enumerate(pos):
            if ca[k] <= 0:
                continue
            v = np.unique(b["vid"][b["starts"][p_]:ends[p_]])
            h = hull_area_xy(geo["ded"][v, :2])
            diag_rows.append((len(v), ca[k], b["area"][CHOSEN_FACTOR][p_], h))
        ok = ca > 0
        for f in CANDIDATE_FACTORS:
            ratios[f].extend((b["area"][f][pos][ok] / ca[ok]).tolist())
            cover_anchor[f].extend(b["cover"][f][pos].tolist())
        anchor_area.extend(b["area"][CHOSEN_FACTOR][pos].tolist())
        nd_anchor.extend(b["n_distinct"][pos].tolist())
        i_pos = np.searchsorted(b["rows"], np.flatnonzero(interp))
        filled_area.extend(b["area"][CHOSEN_FACTOR][i_pos].tolist())
        nd_filled.extend(b["n_distinct"][i_pos].tolist())
        # gaps: maximal runs of interpolated rows, bracketed by the adjacent anchors
        d = np.diff(np.concatenate([[0], interp.astype(np.int8), [0]]))
        run_starts, run_ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1
        anchors_all = np.flatnonzero(is_anchor)
        for s, e in zip(run_starts, run_ends):
            li = np.searchsorted(anchors_all, s) - 1
            ri = np.searchsorted(anchors_all, e, side="right")
            if li < 0 or ri >= len(anchors_all):
                raise ValueError(f"{pqf.name}: gap {s}-{e} without bracketing anchors")
            la, ra = anchors_all[li], anchors_all[ri]
            if la != s - 1 or ra != e + 1 or not (has[la] and has[ra]):
                raise ValueError(f"{pqf.name}: gap {s}-{e} not directly bracketed by anchors with sets")
            n_gaps += 1
            for f in CANDIDATE_FACTORS:
                den = 0.5 * (full[f][la] + full[f][ra])
                if den == 0:
                    dips_zero_den[f] += 1
                    continue
                dips[f].append(float(np.min(full[f][s:e + 1]) / den))
        print(f"  {pqf.name[:60]}: rows {len(b['rows'])}, anchors {len(a_rows)}", flush=True)

    def q(x):
        x = np.asarray(x, float)
        return dict(n=int(len(x)), median=float(np.median(x)), q25=float(np.quantile(x, .25)),
                    q75=float(np.quantile(x, .75)), p05=float(np.quantile(x, .05)),
                    p95=float(np.quantile(x, .95))) if len(x) else dict(n=0)
    res = dict(session=session, kind=kind, n_blocks=len(blocks), triangulation=geo["diag"],
               n_gaps=n_gaps, depth_parity=dict(anchors_with_entries=depth_n, bitwise_equal=depth_eq),
               per_factor={str(f): dict(G1_ratio=q(ratios[f]), G2_dip=q(dips[f]),
                                        dip_zero_denominator=dips_zero_den[f],
                                        coverage_anchor=q(cover_anchor[f]),
                                        coverage_anchor_mean=float(np.mean(cover_anchor[f])))
                           for f in CANDIDATE_FACTORS},
               chosen_factor=CHOSEN_FACTOR,
               anchor_area=q(anchor_area), filled_area=q(filled_area),
               anchor_area_zero_share=float(np.mean(np.asarray(anchor_area) == 0)),
               filled_area_zero_share=float(np.mean(np.asarray(filled_area) == 0)),
               n_distinct_anchor=q(nd_anchor), n_distinct_filled=q(nd_filled),
               depth_abs_diff_max=float(np.max(depth_absdiff)),
               depth_rel_diff_max=float(np.max(depth_reldiff)))
    dr = np.asarray(diag_rows)
    hull_ok = dr[:, 3] > 0
    res["anchor_decomposition"] = dict(
        n=int(hull_ok.sum()),
        area1khz_over_hullxy=q(dr[hull_ok, 2] / dr[hull_ok, 3]),
        contact_area_over_hullxy=q(dr[hull_ok, 1] / dr[hull_ok, 3]),
        ratio_by_distinct_vertices={f"{lo}-{hi}": q(dr[(dr[:, 0] >= lo) & (dr[:, 0] < hi), 2]
                                                  / dr[(dr[:, 0] >= lo) & (dr[:, 0] < hi), 1])
                                    for lo, hi in ((3, 20), (20, 50), (50, 100), (100, 200), (200, 400), (400, 10**6))},
        contact_area_per_distinct_vertex=q(dr[:, 1] / dr[:, 0]))
    return res, geo, dict(ratios=ratios, dips=dips, cover=cover_anchor, decomposition=dr)


def plot_edges(geo, session, kind):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    r = geo["edge_len"] / geo["median_edge"]
    ax.hist(r, bins=np.linspace(0, max(8, r.max() * 1.02), 160), color=SESSION_COLOURS[kind])
    ax.set_yscale("log")
    for f in CANDIDATE_FACTORS[:-1]:
        ax.axvline(f, color="#555", lw=0.8, ls="--" if f != CHOSEN_FACTOR else "-")
        ax.text(f, ax.get_ylim()[1] * 0.6, f"{f:g}", fontsize=8, ha="left", color="#333")
    ax.set_xlabel(f"XY edge length / median (median = {geo['median_edge']:.2f} mm)")
    ax.set_ylabel("unique edges (log)")
    ax.set_title(f"{session} ({kind}-snapshot): dedup-frame XY Delaunay edge lengths", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"phase0_edges_{session}.png", dpi=150)
    plt.close(fig)


def plot_dropped(geo, session, kind):
    xy, t = geo["ded"][:, :2], geo["tri"]
    drop = geo["tri_ratio"] > CHOSEN_FACTOR
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.add_collection(PolyCollection(xy[t[~drop]], facecolor="#DDDDDD", edgecolor="#999999", lw=0.2))
    ax.add_collection(PolyCollection(xy[t[drop]], facecolor="#D55E00", alpha=0.6, edgecolor="#D55E00", lw=0.5))
    ax.scatter(xy[:, 0], xy[:, 1], s=1, color="#333")
    ax.set_aspect("equal")
    ax.autoscale()
    ax.set_xlabel("dedup-frame x (mm)")
    ax.set_ylabel("dedup-frame y (mm)")
    ax.set_title(f"{session}: {drop.sum()} of {len(t)} triangles dropped at max_edge_factor={CHOSEN_FACTOR:g} (orange)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"phase0_dropped_{session}.png", dpi=150)
    plt.close(fig)


def plot_distributions(all_raw):
    for key, xlabel, rng, fname in (("ratios", "area_1khz / contact_area (anchors, contact_area > 0)", (0, 3), "ratio"),
                                    ("dips", "gap dip = min filled area_1khz / mean anchor area_1khz", (0, 2), "dip"),
                                    ("cover", "anchor coverage: share of distinct vertices in >= 1 complete triangle", (0, 1), "coverage")):
        fig, ax = plt.subplots(figsize=(7, 3.6))
        for (session, kind), raw in all_raw.items():
            x = np.clip(np.asarray(raw[key][CHOSEN_FACTOR]), *rng)
            ax.hist(x, bins=np.linspace(*rng, 61), histtype="step", lw=2, color=SESSION_COLOURS[kind],
                    density=True, label=f"{session} ({kind}), median {np.median(raw[key][CHOSEN_FACTOR]):.3f}")
        if key == "ratios":
            for g in (0.5, 2.0):
                ax.axvline(g, color="#555", lw=0.8, ls="--")
        if key == "dips":
            ax.axvline(0.5, color="#555", lw=0.8, ls="--")
        ax.set_xlabel(xlabel + " (clipped to axis)")
        ax.set_ylabel("density")
        ax.legend(fontsize=8, frameon=False)
        ax.set_title(f"max_edge_factor = {CHOSEN_FACTOR:g}", fontsize=10)
        fig.tight_layout()
        fig.savefig(OUT_DIR / f"phase0_{fname}.png", dpi=150)
        plt.close(fig)


def main():
    results, all_raw = [], {}
    for session, kind in SESSIONS:
        print(session, kind, flush=True)
        res, geo, raw = analyse_session(session, kind)
        results.append(res)
        all_raw[(session, kind)] = raw
        plot_edges(geo, session, kind)
        plot_dropped(geo, session, kind)
    plot_distributions(all_raw)
    (OUT_DIR / "phase0_metrics.json").write_text(json.dumps(results, indent=2))
    for r in results:
        pf = r["per_factor"][str(CHOSEN_FACTOR)]
        print(r["session"], r["kind"], "G1 median", pf["G1_ratio"].get("median"),
              "G2 median", pf["G2_dip"].get("median"), "coverage median", pf["coverage_anchor"].get("median"))


if __name__ == "__main__":
    main()
