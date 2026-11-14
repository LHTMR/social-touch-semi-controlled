"""Markdown table of the Phase 3 verification JSONs (``verify_<session>.json`` beside this file).

    python results_table.py <runtimes.json>
``runtimes.json``: ``{session: {"stage_s": float, "aggregate_s": float}}`` (wall times of run_phase3.py).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def fmt(v, nd=2):
    return "—" if v is None else f"{v:.{nd}f}"


def main() -> None:
    runtimes = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")) if len(sys.argv) > 1 else {}
    rows = []
    head = ("| Session | Blocks | Rows | Anchors in span (outside) | Gaps | Filled rows (each column) | "
            "Anchor values: area/depth, location (NaN) | NaN rows: area/depth, location | "
            "Stage s (new / old) | Aggregate s | Off-surface filled mm median / p99 / max | "
            "Anchor baseline mm median / p99 / max | > 15 mm | Checks |")
    rows.append(head)
    rows.append("|" + "---|" * 14)
    tot_new = tot_old = 0.0
    for path in sorted(HERE.glob("verify_*.json")):
        r = json.loads(path.read_text(encoding="utf-8"))
        s = r["session"]
        pc = r["per_column"]
        area, loc = pc["contact_area_1khz"], pc["contact_location_x_1khz"]
        rt = runtimes.get(s, {})
        f, a = r["off_surface_filled_mm"], r["off_surface_anchor_mm"]
        tot_new += rt.get("stage_s", r["stage_runtime_s_new"])
        tot_old += r["stage_runtime_s_old"]
        rows.append(
            f"| {s} | {r['blocks']} | {r['n_rows']:,} | {r['n_anchors_in_span']:,} ({r['n_anchors_outside_span']}) "
            f"| {r['n_gaps']:,} | {r['n_filled']:,} | {area['anchor']:,}, {loc['anchor']:,} ({loc['anchor_nan']:,}) "
            f"| {area['nan']:,}, {loc['nan']:,} "
            f"| {fmt(rt.get('stage_s', r['stage_runtime_s_new']), 0)} / {fmt(r['stage_runtime_s_old'], 0)} "
            f"| {fmt(rt.get('aggregate_s'), 0)} "
            f"| {fmt(f['median'])} / {fmt(f['p99'])} / {fmt(f['max'])} "
            f"| {fmt(a['median'])} / {fmt(a['p99'])} / {fmt(a['max'])} "
            f"| {r['n_filled_over_15mm']} | {'pass' if r['ok'] else 'FAIL'} |")
    print("\n".join(rows))
    print(f"\nStage total: new {tot_new:.0f} s ({tot_new / 3600:.2f} h), old {tot_old:.0f} s ({tot_old / 3600:.2f} h)")


if __name__ == "__main__":
    main()
