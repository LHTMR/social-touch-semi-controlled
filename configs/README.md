# configs/

YAML configuration files for the social-touch Kinect processing pipeline.

## Directory structure

```
configs/
├── *_dag.yaml              # Root-level pipeline DAGs (tracked)
├── _dag_templates/         # Template DAG files for generating new configs
├── forearm_configs/        # Per-session forearm extraction parameters
└── kinect_configs/         # Per-recording-block Kinect acquisition configs
```

## Root-level DAG files (tracked)

Each root-level `*_dag.yaml` file defines a task graph for one workflow: which
processing steps are enabled, their options, and their `depends_on` dependencies.
They map directly to the top-level workflow scripts in `code/scripts/`:

| Config file | Workflow script |
|-------------|----------------|
| `primary_workflow_kinect_auto_dag.yaml` | `primary_workflow_kinect_auto.py` |
| `preprocess_workflow_kinect_auto_dag.yaml` | `preprocess_workflow_kinect_auto.py` |
| `preprocess_workflow_kinect_manual_dag.yaml` | `preprocess_workflow_kinect_manual.py` |
| `preprocess_workflow_kinect_visualisation_dag.yaml` | `preprocess_workflow_kinect_visualisation.py` |
| `postprocess_workflow_kinect_auto_dag.yaml` | `postprocess_workflow_kinect_auto.py` (`merged_root_dirname` redirects every per-block `session_merged_output_dir`; `exclude_failed_frame_placement` and `excluded_blocks` leave blocks out); last task `apply_manual_alignment` applies the per-block decisions of the alignment review window and refuses while any block is not `review_completed`) |
| `merging_pipeline_neuron_to_kinect_auto_dag.yaml` | `merging_pipeline_neuron_to_kinect_auto.py` (`unify_dataset` merges with frame placement by default, `merge_method: frame_placement`, outputs under `merged_root_dirname` = `3_merged`; `merge_method: legacy` runs the earlier whole-recording-lag merge into `legacy_merged_root_dirname` = `3_merged_legacy`, and the run raises if the two roots are equal; `schema_reference_root_dirname` = `3_merged_legacy` supplies the header-only column reference of the frame placement merged CSV) |
| `merging_pipeline_frame_placement_dag.yaml` | superseded by the main merging DAG above (same script, same frame placement parameters); kept so earlier commands still run |

## `_dag_templates/`

Parameterised templates used to generate session-specific DAG configs
programmatically. Not intended to be run directly.

## `forearm_configs/`

One YAML per recording session containing forearm extraction parameters (data
paths, ROI settings). Files are named `session_<date>_<id>.yaml`.

## `kinect_configs/`

Per-recording-block Kinect acquisition configs, named
`kinect_config_<date>_<id>_..._block-order<N>.yaml`. Files are grouped into
subdirectories by session subset (e.g. `valid_configs_ST13-01/`, `all_configs/`,
`tmp_specific/`) to make it easy to point a workflow at a specific batch.

## `.gitignore` rules

Only root-level YAML files are tracked. YAML files inside subdirectories are
gitignored because they contain machine-specific absolute paths and are
generated or hand-crafted per researcher workstation:

```gitignore
configs/**/*.yaml   # ignore per-session/block configs in subdirectories
!configs/*.yaml     # except root-level DAG files
```

This means `forearm_configs/*.yaml` and `kinect_configs/**/*.yaml` are **not**
under version control. They must be created locally before running a workflow.

## Config loading

Pipeline DAG files are loaded by `utils.DagConfigHandler`
(`code/src/utils/pipeline/`). Kinect block configs are loaded by
`primary_processing.KinectConfigFileHandler`.

## Contact edge projection (`project_contact_edges`)

Step 6b of `postprocess_workflow_kinect_auto_dag.yaml`, between `interpolate_contacts_on_forearm` and `aggregate_session`.
For each touch it fills the two edge gaps (the 1 kHz rows between the first contact frame and the Kinect frame before
it, and between the last contact frame and the one after it) by projecting each contacted forearm vertex along the
hand's measured velocity: contact starts at `t_edge - d/s` (onset) and ends at `t_edge + d/s` (offset), with `d` the
measured depth and `s` the hand speed along the vertex's inward normal. It rewrites `blocks_contact_interpolated/` in
place (the interpolated parquet becomes schema version 4 with the column `is_edge_projected`; the CSV gains
`contact_points_is_edge_projected` and its edge rows get `contact_depth_1khz`, `contact_area_1khz`, `contact_detected` = 1
(so a mask by `contact_detected` keeps the projected ramps; `single_touch_id` stays empty there) and, where contact is
projected, `in_valid_touch` = the touch label) and records its options and counts under the key `edge_projection` of the
block's `*_interpolation_report.json`. A block is skipped when that key records the same options; with other options or
`force_processing` the earlier projection is replaced. Set `enabled: false` on the task to leave the step 6 files as they are.

Options (all required): `min_normal_speed_mm_s` (vertices at or below this speed along the normal cannot be projected),
`unprojectable` (`exclude` or `midpoint`), `rescale_if_clamped_share_above` (in (0, 1]; above this share of
vertices outside the gap the edge's times are rescaled by one factor so the last one lands on the neighbouring frame;
1.0 = never rescale). Inputs besides step 6: each block's `*_handmodel_motion_stabilised.npz`, the session's
`*_registration_transforms.json` (absent = single forearm, identity), `forearm_deduped/` (normals) and, optionally,
`<session>_forearm_mesh_bpa.obj` in the merged session folder (without it the projected rows get no area).
Model and rules: `code/src/postprocessing/contact_interpolation/edge_projection.py`.

## Manual alignment review (`apply_manual_alignment`)

Review window options (under `review:`): `band_mode` (`single_touch`, default, or `contact_detected`: the background shading at launch; a "Shading" button in the window switches it and the choice persists across touches, blocks and sessions; `contact_detected` shades the runs where `contact_detected` is 1 in `contact_band_color` at `contact_band_alpha`, drawn at the block's row resolution, with no labels), `onset_fallback` (`single_touch_segment`, default in the DAG: a touch with no detectable contact onset starts at its single-touch segment, flagged "seg onset" in its title and drawn with a dotted magenta mark; `none`: such touches are left out), `show_single_touch_bands` (default true; a translucent band per approved single touch, `single_touch_id` > 0, labelled with its id, alternating `single_touch_band_colors` [green, red] at `single_touch_band_alpha` as in the single-touch review GUI; contact outside any touch gets none; bands extend `single_touch_band_tail_ms` past the touch's last frame and follow the camera shift), `advance_after_approve`, `gesture_column`.

Last task of `postprocess_workflow_kinect_auto_dag.yaml`. One constant shift per neuron x block of all
camera-derived columns against the nerve columns, set by hand:

1. `python code/scripts/review_manual_alignment.py --dag-config configs/postprocess_workflow_kinect_auto_dag.yaml`
   (in the `social-touch` environment, `PYTHONPATH=code/src;code/scripts`). Approve every block, shift 0 included.
2. Run the postprocess workflow. The task refuses, writing nothing, and lists the unreviewed blocks otherwise.

Options: `max_abs_shift_ms` (bound on the shift in whole ms; `null` or absent = no bound, the DAG sets `null`), `shift_step_ms`, `slider_range_ms` (span of the review window's slider, default 200; widens for a larger stored shift, never limits a decision), `slider_log_linear_ms` (width of the near-linear zone of the symmetric-log slider, default 8), `slider_positions` (slider positions per side, default 1000), `slider_tick_labels_ms` (scale printed under the slider), `review.overview_ready_ttl_s` (seconds a session's "data updated" check is reused), `decisions_dirname`, `aggregate_label`,
`nerve_columns`, `camera_columns`, `camera_column_prefixes`, `camera_column_suffixes` (every block column must
match exactly one side), and the `review:` block (window settings and delay-reading windows).
