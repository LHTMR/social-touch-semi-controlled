"""Phase 3 runner: recompute ``interpolate_contacts_on_forearm`` (+ ``aggregate_session``) for one session.

Calls the stage driver and the aggregator directly with ``force_processing=True``
(no DAG YAML edit, no upstream task touched). The interpolation options are read
from the worktree's ``configs/postprocess_workflow_kinect_auto_dag.yaml``
(ruamel round-trip, read only), minus ``force_processing``.

Run with the worktree code on the path:
    PYTHONIOENCODING=utf-8 PYTHONPATH="<wt>/code/src;<wt>/code/scripts" python run_phase3.py \
        --session 2022-06-14_ST13-01 [--blocks 01 02] [--aggregate]

Prints a JSON line ``PHASE3_RESULT {...}`` with the runtimes.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import open3d  # noqa: F401  (same import order as postprocess_workflow_kinect_auto.py)
from ruamel.yaml import YAML

WORKTREE = Path(__file__).resolve().parents[6]
DATA_ROOT = Path(r"F:/liu-onedrive-nospecial-carac/_Teams/Social touch Kinect MNG/02_data/semi-controlled")
DAG_YAML = WORKTREE / "configs" / "postprocess_workflow_kinect_auto_dag.yaml"
TASK = "interpolate_contacts_on_forearm"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", required=True)
    parser.add_argument("--blocks", nargs="*", default=None, help="block-order NN to run (default all)")
    parser.add_argument("--aggregate", action="store_true")
    parser.add_argument("--skip-stage", action="store_true")
    args = parser.parse_args()

    import postprocessing.contact_interpolation as ci
    if not Path(ci.__file__).resolve().is_relative_to(WORKTREE):
        raise RuntimeError(f"contact_interpolation imported from {ci.__file__}, not the worktree {WORKTREE}")
    import _5_postprocessing.interpolate_contacts_on_forearm  # noqa: F401
    driver = sys.modules["_5_postprocessing.interpolate_contacts_on_forearm"]
    from _4_merging.aggregate_blocks_session import aggregate_session_blocks
    from postprocessing.depth_field_stage_io import depth_field_path_for_csv
    if not Path(driver.__file__).resolve().is_relative_to(WORKTREE):
        raise RuntimeError(f"driver imported from {driver.__file__}")
    print(f"contact_interpolation: {ci.__file__}\ndriver: {driver.__file__}", flush=True)

    yaml = YAML(typ="rt")
    with DAG_YAML.open("r", encoding="utf-8") as handle:
        dag = yaml.load(handle)
    options = {k: v for k, v in dict(dag["tasks"][TASK]["options"]).items() if k != "force_processing"}
    print(f"options: {options}", flush=True)

    session = args.session
    sdir = DATA_ROOT / "3_merged" / session
    rf_dir = sdir / "blocks_rf_centered"
    out_dir = sdir / "blocks_contact_interpolated"
    all_csvs = sorted(rf_dir.glob(f"{session}_semicontrolled_block-order-*_merged_data_pca-xyz.csv"))
    if not all_csvs:
        raise FileNotFoundError(f"no block CSV in {rf_dir}")
    existing = sorted(p.name for p in out_dir.glob("*_merged_data_pca-xyz.csv"))
    if existing != [p.name for p in all_csvs]:
        raise RuntimeError(f"{session}: blocks_rf_centered {[p.name for p in all_csvs]} != "
                           f"blocks_contact_interpolated {existing}")
    plys = sorted((sdir / "forearm_rf_centered").glob("*.ply"))
    if len(plys) != 1 or plys[0].name != f"{session}_forearm.ply":
        raise RuntimeError(f"{session}: expected one forearm_rf_centered/{session}_forearm.ply, got {plys}")
    forearm = plys[0]

    csvs = all_csvs
    if args.blocks:
        wanted = {f"block-order-{b}" for b in args.blocks}
        csvs = [p for p in all_csvs if any(w in p.name for w in wanted)]
        if len(csvs) != len(wanted):
            raise RuntimeError(f"blocks {sorted(wanted)} not all found in {rf_dir}")

    result = {"session": session, "blocks": [p.name for p in csvs]}
    if not args.skip_stage:
        started = time.perf_counter()
        driver.interpolate_contacts_on_forearm(
            csvs, forearm, out_dir, session_id=session, interpolation_options=options,
            input_parquets=None, force_processing=True)
        result["stage_runtime_s"] = round(time.perf_counter() - started, 1)
        print(f"stage done in {result['stage_runtime_s']} s", flush=True)

    if args.aggregate:
        if args.blocks:
            raise ValueError("--aggregate needs all blocks (omit --blocks)")
        out_csvs = [out_dir / p.name for p in all_csvs]
        out_parquets = [driver.block_stage_outputs(p, depth_field_path_for_csv(p), out_dir)
                        .interpolated_depth_field for p in all_csvs]
        started = time.perf_counter()
        aggregate_session_blocks(
            input_paths=out_csvs,
            output_path=sdir / f"{session}_semicontrolled_aggregated_session.csv",
            input_parquets=out_parquets,
            aggregated_parquet_path=sdir / f"{session}_semicontrolled_aggregated_contact_depth_field_interpolated.parquet",
            forearm_ply_path=forearm, force_processing=True)
        result["aggregate_runtime_s"] = round(time.perf_counter() - started, 1)
        print(f"aggregate done in {result['aggregate_runtime_s']} s", flush=True)
    print("PHASE3_RESULT " + json.dumps(result), flush=True)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(name)s - %(message)s")
    main()
