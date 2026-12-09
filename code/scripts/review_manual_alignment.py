"""Open the manual alignment review window (last, manual stage of the pipeline).

For each neuron x block of the sessions listed in the postprocess DAG config, set
one constant shift of the camera-derived signals against the nerve signals
(bounded to +/-1 camera frame, default 0) and approve it. The decision is
written to ``<merged root>/<session>/manual_alignment/<block>_manual_alignment.json``;
``apply_manual_alignment`` (postprocess DAG) refuses any block not approved.

Run from the repository root, in the ``social-touch`` environment, with
``PYTHONPATH=code/src;code/scripts``::

    python code/scripts/review_manual_alignment.py \
        --dag-config configs/postprocess_workflow_kinect_auto_dag.yaml [--session ST16-05]
"""

from __future__ import annotations

import argparse
import functools
import getpass
import logging
import sys

import pandas as pd
from pathlib import Path

from PyQt5.QtWidgets import QApplication

import utils.path_tools as path_tools
from primary_processing import KinectConfig, KinectConfigFileHandler
from utils import DagConfigHandler
from utils.pipeline.session_config_resolver import resolve_session_configs

from postprocessing.manual_alignment.alignment_decision import AlignmentLimits
from postprocessing.manual_alignment.gui.alignment_review_window import (
    AlignmentReviewWindow,
    ViewOptions,
)
from postprocessing.manual_alignment.overview import ReadyCache, neurons_from_options, scan_overview
from postprocessing.manual_alignment.review_blocks import (discover_blocks, first_unreviewed_index,
                                                                  first_unreviewed_of)
from postprocessing.manual_alignment.touch_delay import DelayParams

TASK_NAME = "apply_manual_alignment"


def session_output_dirs(dag: DagConfigHandler, configs_dir: Path, data_root: Path) -> list[Path]:
    entries = dag.get_parameter("kinect_configs")
    merged_root_dirname = dag.get_parameter("merged_root_dirname")
    dirs = []
    for block_file in resolve_session_configs(entries, configs_dir / "kinect_configs"):
        data = KinectConfigFileHandler.load_and_resolve_config(block_file)
        config = KinectConfig(config_data=data, database_path=data_root).with_merged_root(merged_root_dirname)
        dirs.append(Path(config.session_merged_output_dir))
    return sorted(set(dirs))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dag-config", type=Path, required=True)
    parser.add_argument("--session", nargs="+", default=None,
                        help="keep sessions whose folder name contains one of these texts (e.g. ST16-05)")
    parser.add_argument("--reviewer", default=None, help="name written to the decision (default: DAG config, then OS user)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s", stream=sys.stderr)
    dag = DagConfigHandler(args.dag_config)
    options = dag.get_task_options(TASK_NAME)
    review = options["review"]
    limits = AlignmentLimits.from_options(options)
    params = DelayParams.from_options(review)
    view = ViewOptions(float(review["initial_view_span_s"]), float(review["touch_view_halfwidth_s"]),
                       float(review["depth_headroom_fraction"]), float(review["depth_default_max_mm"]),
                       bool(review["show_contact_area_panel"]), bool(review["show_hand_speed_panel"]),
                       bool(review["show_led_ttl_panel"]), int(review["grid_rows"]), int(review["grid_columns"]),
                       str(review["default_view"]), bool(review.get("advance_after_approve", True)),
                       bool(review.get("show_single_touch_bands", True)),
                       tuple(str(c) for c in review.get("single_touch_band_colors", ("#44ff44", "#ff4444"))),
                       float(review.get("single_touch_band_alpha", 0.12)),
                       float(review.get("single_touch_band_tail_ms", 33.0)),
                       str(review.get("band_mode", "single_touch")),
                       str(review.get("contact_band_color", "#b39ddb")),
                       float(review.get("contact_band_alpha", 0.25)))
    reviewer = args.reviewer or review.get("reviewer") or getpass.getuser()

    dirs = session_output_dirs(dag, Path("configs"), path_tools.get_project_data_root())
    all_dirs = list(dirs)     # the Overview tab covers every session, whatever --session says
    if args.session:          # optional filter; without it every session that has blocks ready is loaded
        dirs = [d for d in dirs if any(text in d.name for text in args.session)]
    # Sessions in neuron order (the config's overview.neurons), then any other; only sessions whose blocks
    # carry the edge-projected column (step 6b done) are offered. Everything is read from disk now and
    # again on every block change, so a session updated since an earlier launch is picked up by relaunching.
    neurons = neurons_from_options(review)
    neuron_of = {n.session_id: n.neuron for n in neurons}
    rank = {n.session_id: n.neuron for n in neurons}
    dirs = sorted(dirs, key=lambda d: (rank.get(d.name, 10_000), d.name))
    edge_column = str(review["edge_projected_column"])
    blocks = []
    for directory in dirs:
        entries = discover_blocks([directory], options)
        if entries and edge_column in pd.read_csv(entries[0].csv_path, nrows=0).columns:
            blocks += entries
        else:
            print(f"skipped (no blocks ready for review): {directory.name}")
    if not blocks:
        print(f"No block ready for review under {review['input_dirname']}/ of: {[str(d) for d in dirs]}")
        return 1
    # start: the first session of review.start_session_order with an unreviewed block, else the first unreviewed
    start_index = None
    for name in review.get("start_session_order", []) or []:
        part = [i for i, e in enumerate(blocks) if str(name) in e.label]
        sub = [blocks[i] for i in part]
        if sub and first_unreviewed_of(sub, limits) is not None:
            start_index = part[first_unreviewed_of(sub, limits)]
            break
    if start_index is None:
        start_index = first_unreviewed_index(blocks, limits)

    app = QApplication.instance() or QApplication(sys.argv)
    window = AlignmentReviewWindow(blocks, limits, params, view, reviewer,
                                   start_index=start_index, neuron_of=neuron_of,
                                   background=True,     # block files load off the GUI thread
                                   overview_scan=functools.partial(
                                       scan_overview, neurons_from_options(review), all_dirs, options, limits,
                                       ReadyCache(float(review.get("overview_ready_ttl_s", 300)))))
    window.resize(1400, 950)
    window.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
