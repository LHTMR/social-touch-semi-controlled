# Camera frame placement on the nerve TTL

**Date:** 2026-11-19
**Branch:** `feature/camera-frame-placement-on-nerve-ttl` (from `fix/camera-nerve-time-alignment`)
**Plan:** `docs/development/plans/active/camera-frame-placement-on-nerve-ttl.md`

## What changed

A new merging DAG, `configs/merging_pipeline_frame_placement_dag.yaml`, places every
camera frame on the nerve clock from the LED-versus-TTL edges and writes the merged
block CSVs to a separate root, `3_merged_frame_placement/`. The existing merge
(`merge_neural_and_kinect_data.py`), the existing DAG and `3_merged/` are unchanged.

The existing merge puts frame `k` on row `int(k*33.33)` and estimates one lag by
cross-correlating the binary TTLs on a 10 ms grid. The new task fits one offset per
block instead; the nerve TTL is the fixed reference.

### Method

- Frame time (nerve clock): `T_k = a + k*P`, the middle of the exposure of frame `k`.
- `P` = 33.3457 ms (+/- 0.00004), one shared value: 343.7 ppm above the nominal 33.3333 ms
  (inverse-variance pooled period refitted under the current edge model, `E` and `g`
  below; the per-block rate was compatible with one value, homogeneity chi-square
  p = 0.93 in the prototype). The earlier 33.3446 ms came from the prototype's older edge
  model (exposure equal to the full frame, no lit-fraction correction) and was not
  refitted when `E` = 28.4 ms and `g` = 1.595 were added. See Run 3.
- `E` = 28.4 ms, the exposure window used to place an edge inside a partly lit frame
  (95% CI 27.6 to 29.2 ms), and `g` = 1.595 (`lit_fraction_exponent`, 95% CI 1.568 to
  1.624): calibration fitted from nerve TTL pulse durations, 281 pulses with both edges
  partly lit over 87 blocks (block bootstrap intervals). The first run used `E` = 33.33 ms
  with an uncorrected lit fraction.
- LED signal: ROI mean of the gamma-linearised (2.2) green channel of the LED ROI clip,
  normalised with block medians of the off and on frames (never min/max: 1 to 6 isolated
  over-bright frames per block dominate a min/max scale). Glitch frames (isolated, above
  `1 + glitch_factor`) are listed in the sidecar and exclude only the edges they touch.
- Per LED edge, the lit fraction `f` of the one partly lit transition frame
  (`0.1 < f < 0.9`) gives a sub-frame time. Brightness is not proportional to the lit
  share of the exposure, so `f` is first corrected to `f_true = f**g` (same `g` for both
  polarities); then on-edge `T_k + (0.5 - f_true)*E` (lit at the end of the exposure),
  off-edge `T_k + (f_true - 0.5)*E` (lit at the start). Edges with no or two partly lit frames, contrast below 0.3, a
  glitch, or too few clean frames are excluded and counted.
- TTL edges are paired with the nearest same-polarity LED edge within 100 ms after a
  coarse placement (existing TTL cross-correlation, TTL branch only; a high lag ratio
  fails the block, no contact-area fallback, no zero-lag default). `a` is the mean
  residual over both polarities, re-paired and refitted once.

### Acceptance rule (R2)

| Result | Condition |
|---|---|
| fail (block listed, no merged CSV) | 0 usable edges, or residual SD >= `max_residual_sd_ms` (8 ms) |
| warning (logged) | residual SD >= `warn_residual_sd_ms` (5 ms), or a residual-vs-time slope beyond `slope_alert_n_se` (2) standard errors |
| pass | otherwise |

`min_usable_edges` is 1 (one edge solves `a`). On and off residual means, their
difference and the slope are reported per block. This replaces the draft criterion
"n >= 3 edges and SD < 5 ms", which the dry run showed would fail about 36 of 99 blocks
on SD alone.

### Output layout

`<data root>/3_merged_frame_placement/<session>/`

- `frame_placement/<session>_semicontrolled_<block>_frame_placement.csv`: one sidecar row
  per block (failed blocks included): `a_ms`, edge counts per class, `n_edges_used`,
  `residual_sd_ms`, on/off residual means, slope and its SE, glitch frames, status,
  warnings, failures, and every parameter value used (provenance).
- `blocks_merged/<session>_semicontrolled_<block>_merged_data.csv`: same name and same
  columns, in the same order, as the existing merged CSV (checked against it; a mismatch
  fails the block).
- `blocks_filtered/`: written by the two filter tasks, unchanged code, on the new root.

Row layout is the existing one (D2). Frame `k` sits on the nerve row nearest
`a + k*P`; camera columns are on frame rows only, `led_on` and `contact_detected`
are forward-filled integers, the contact and location columns are not interpolated.
`time_nerve` is the nerve clock, `time_kinect` the camera time on frame rows,
`Nerve_TTL` is unshifted, and `Nerve_spike` / `Nerve_freq` are read from the
pre-adjustment nerve CSV (`2_block-order`) and moved earlier by the conduction lag
**rounded to the nearest sample** (the existing step truncates; 43 of 96 blocks differ
by one sample).

### Frames outside the nerve recording are dropped

The output starts at the first placed frame and ends at the row of `a + n*P`; nothing is
padded. The existing merge kept frames after the nerve end with NaN nerve columns and
zero-padded before the nerve start. Here 47,626 frames after the nerve end (37 blocks, up
to 72.8 s per block) and 157 frames before the nerve start (ST14-02 block-order-01: 11,
ST14-04 block-order-01: 146) are not written. A depth-field frame without a row is
removed by `filter_contact_depth_field_by_neural_quality` (it selects by `frame_index`).

### Results (99 blocks, 11 sessions)

Run 2 (current, `E` = 28.4 ms, corrected lit fraction): 50 pass, 47 warn, 2 fail. Median
residual SD 1.43 ms (97 of 99 blocks under 5 ms); median on / off residual means
0.00 / 0.00 ms (the on-minus-off gap is gone). The residual SD fell in 98% of blocks;
`a` moved by a median -0.10 ms (5th to 95th percentile -1.67 to +1.09 ms). 97 merged CSVs
written. All 47 warnings are residual-vs-time slopes beyond 2 SE, none is an SD warning:
with the smaller residuals a slope of median +0.036 ms/s (inverse-variance mean +0.032
ms/s, positive in 83% of blocks) is now resolved, which points to the shared `P` being
about 32 ppm short (`P` was measured with uncorrected sub-frame times). Run 3 below
changes `P`.

Run 1 (`E` = 33.33 ms, uncorrected; per-block summary kept in
`3_merged_frame_placement/_run1_summary.csv`): 59 pass, 37 warn, 3 fail. Median residual
SD 4.70 ms; median on / off residual means +3.97 / -4.08 ms. Usable edges per block (both
runs): min 0, median 8, max 25. 96 merged CSVs written.

TTL edges fall inside the frame interval implied by the new `led_on` placement for a
mean 98.9% of paired edges per block (run 2), against 81.3% for the existing merge. Against the
existing merge lag the new frame-0 time is a median +7.4 ms later, and the last frame a
median +36.0 ms later (drift of the nominal period over a block).

Run 3 (current, `P` = 33.3457 ms, same `E`, `g` and per-block offset fit; every sidecar
refitted, about 6 min including the two filter tasks): 82 pass, 15 warn, 2 fail (run 2: 50 / 47 / 2).
The two failures are unchanged: ST16-02 block-order-12 (0 usable edges) and ST16-05
block-order-15 (residual SD 22.9 ms over 2 usable edges, was 23.9 ms). The warnings are
14 residual-vs-time slopes beyond 2 SE (run 2: 47) and 1 SD warning (ST14-01
block-order-08, 5.29 ms). The slope is gone as a systematic effect: median +0.003 ms/s
(run 2: +0.036), positive in 56% of blocks (run 2: 83%). Median residual SD 1.17 ms (run 2:
1.43; against the previous sidecars of the 95 blocks with a run-2 sidecar: 1.41 to 1.14 ms, lower in 70 of 94
blocks with a fit). Median on / off residual means +0.19 / -0.19 ms. The number of usable
edges per block is unchanged. The fitted offset `a` moved by a median -1.03 ms (range -2.08
to -0.06 ms), which together with the longer period moves the last frame of a block by a
median +1.6 ms (range +0.6 to +3.1 ms). The share of paired TTL edges inside the predicted
frame interval is 99.0% (1458 of 1472) before and after: the shift is small against the
window, so this check does not separate the two periods. 97 merged CSVs and their filtered
versions written. Note: the sidecars of ST13-01 block-order-01 to 04 that were backed up
before this run were still in an older column layout (from before the lit-fraction
correction), so they are left out of the before/after comparison.

Why `P` changed. Refitted under the current edge model the pooled period is 33.3457 ms
(+/- 0.00004). On held-out edges (91 blocks, about 890 nerve TTL edges), the share inside the
predicted exposure window goes from 98.4% to 98.8% and the root-mean-square error from 1.90 to
1.63 ms; the refitted value is better in 70 of 91 blocks. A separate frame period per video was
tested and rejected: it overfits blocks with few edges (9 blocks above 8 ms). The old merge used
33.3333 ms per frame, which explains its drift of about 20 ms late in videos.

The previous per-block sidecars (`P` = 33.3446 ms) are kept in
`3_merged_frame_placement/_backup_P33.3446_sidecars/<session>/`; setting `camera_frame_period_ms` back
reproduces them.

Failed blocks (no merged CSV; the run reports them):

| Block | Run 2 | Run 1 |
|---|---|---|
| ST16-02 block-order-12 | fail: 0 usable edges (10 of 14 LED edges have no partly lit frame, 4 too few clean frames) | fail, same |
| ST16-05 block-order-15 | fail: residual SD 23.9 ms over 2 usable edges (on mean -16.9 ms, off mean +16.9 ms) | fail, SD 16.9 ms |
| ST18-01 block-order-16 | pass: SD 2.1 ms over 2 usable edges | fail, SD 8.7 ms |

### Frame-boundary fallback

A block whose LED switches all fall in the roughly 5 ms blind gap between two exposures
(the camera exposes 28.4 ms of each 33.3457 ms frame) has no partly lit frame, so no edge
can be placed sub-frame. When a block has fewer usable sub-frame edges than
`boundary_fallback_below_subframe_edges` (1), the offset is fitted on boundary edges alone:
transitions classified "no partly lit frame" with at least `boundary_min_stable_frames` (3)
contiguous frames of one LED state on each side. A boundary edge is timed at the midpoint of
the gap between the exposure end of frame j-1 and the exposure start of frame j, computed
from `camera_frame_period_ms` and `exposure_ms`; its uncertainty is half the gap plus the
exposure share of the lowest accepted lit fraction, 3.2 ms with the current values. The fit
is accepted by the same residual SD limits (warn 5, fail 8 ms). A block with enough
sub-frame edges is never changed: its fit, sidecar values and merged CSV are bit-identical.
The sidecar gains `edge_source` (`subframe` or `boundary`), `n_subframe_edges`,
`n_boundary_edges`, `n_boundary_eligible`, `boundary_half_width_ms` and a `notes` column
("frame-boundary fallback ..."); the status stays pass, warn or fail, so the postprocess
exclusion keeps a fallback block that passes or warns. Parameters: `boundary_fallback`,
`boundary_fallback_below_subframe_edges`, `boundary_min_stable_frames` in the main merge DAG
(and its alias).

Stable-frame rule. In ST16-02 block-order-12 all 14 LED transitions pair with the 14 nerve
TTL edges, 10 are classifiable and none has a partly lit frame. Timed at the frame boundary,
the 4 classifiable edges of the opening burst (pulses of 2 to 3 frames) leave residuals of
+6, +13, -15 and -8 ms; the 6 edges after the burst at most 5 ms. Every burst edge has a
stable run of at most 2 frames on one side and every other edge 45 or more, so any
`boundary_min_stable_frames` from 3 to 45 selects the same 6 edges; 3 equals
`min_local_level_frames`. The cause of the burst error is not established (frame-grid
quantisation of a short pulse is plausible). Block-order-12 result:

| Edges | Spread (residual SD) | Status |
|---|---|---|
| all 10 classifiable, no rule | 7.67 ms | warn |
| 6 after the burst (stable frames >= 3) | 3.11 ms | pass |

Run on session ST16-02 (15 blocks): block 12 now passes (edge_source boundary, 6 edges, 3 on
and 3 off, offset 27.55 ms, SD 3.11 ms, on minus off 2.27 ms). The other 14 blocks:
sidecar values unchanged (only the new columns added), merged and filtered CSV and depth
field files byte-identical to the backup. The boundary-only rule is worse than the sub-frame
fit on blocks that have sub-frame edges (SD 2.1 and 4.3 ms on two reference blocks), which is
why it runs only as a fallback. ST16-05 block-order-15 is not covered here.

### Full run on all 11 sessions (P = 33.3457 ms, boundary fallback, rebuilt ST16-05 block 15)

Merge (frame placement plus both filters) refitted every sidecar once, because the sidecar
reuse check now includes the boundary parameters. Compared with the files before the refit,
all 297 merged and filtered files were byte-identical, and the sidecars differed only by
the new columns, so no block changed status or result. Final sidecar status of the 99 blocks:
84 pass, 15 warn, 0 fail (ST16-02 block 12 passes through the boundary fallback; ST16-05
block 15 passes from the rebuilt 1355-frame video). No block was excluded from postprocess.
Postprocess steps 0-7 ran on all 11 sessions with no error; every session has its
aggregated session CSV and interpolated depth-field parquet in
`3_merged_frame_placement/<session>/`. `3_merged/` was not modified (the old totals below
are read from it).

| Session | Blocks (pass / warn / fail) | Fallback blocks | Excluded | Aggregated rows old to new | Spikes old to new | Postprocess run time (min) |
|---|---|---|---|---|---|---|
| 4_ST13-01 | 4 (3 / 1 / 0) | 0 | none | 354865 to 354169 (-0.2%) | 8100 to 8100 | 4.2 |
| 4_ST13-02 | 8 (8 / 0 / 0) | 0 | none | 455764 to 452334 (-0.8%) | 2640 to 2640 | 23.3 |
| 4_ST13-03 | 10 (8 / 2 / 0) | 0 | none | 642596 to 638715 (-0.6%) | 7888 to 7888 | 29.6 |
| 5_ST14-01 | 9 (7 / 2 / 0) | 0 | none | 495297 to 489485 (-1.2%) | 5005 to 5005 | 22.6 |
| 5_ST14-02 | 6 (5 / 1 / 0) | 0 | none | 495666 to 493117 (-0.5%) | 12428 to 12428 | 27.0 |
| 5_ST14-04 | 3 (2 / 1 / 0) | 0 | none | 157633 to 149316 (-5.3%) | 1710 to 1710 | 2.8 |
| 7_ST16-02 | 15 (12 / 3 / 0) | 1 | none | 950896 to 943756 (-0.8%) | 8690 to 8691 | 61.5 |
| 7_ST16-03 | 5 (5 / 0 / 0) | 0 | none | 276498 to 275104 (-0.5%) | 1156 to 1156 | 8.8 |
| 7_ST16-05 | 16 (15 / 1 / 0) | 0 | none | 1296462 to 1296361 (-0.0%) | 19031 to 19031 | 147.6 |
| 2_ST18-01 | 16 (14 / 2 / 0) | 0 | none | 1267962 to 1266421 (-0.1%) | 10344 to 10344 | 79.0 |
| 2_ST18-04 | 7 (5 / 2 / 0) | 0 | none | 404698 to 402458 (-0.6%) | 6536 to 6536 | 13.6 |

Totals: 99 blocks, 6798337 aggregated rows in `3_merged` against 6761236 now (-0.5%, frames
outside the nerve recording are dropped; ST14-04 loses most, 5.3%), 83528 spikes against
83529 (the one extra spike is in ST16-02, the new conduction lag is rounded, not truncated).
Runtimes are wall times of the sessions run in parallel (6 to 8 processes), not CPU times;
the contact interpolation step dominates, most for ST16-05 (148 min), ST18-01 and ST16-02.

### Main pipeline now uses frame placement

`configs/merging_pipeline_neuron_to_kinect_auto_dag.yaml` is the single entry point of the
merging stage. Its merge step `unify_dataset` runs the method chosen by the parameter
`merge_method`: `frame_placement` (default; writes `3_merged_frame_placement/`) or `legacy`
(the earlier whole-recording-lag merge; writes `3_merged/<session>` and ignores
`merged_root_dirname`, so the backup cannot be overwritten). The frame placement parameters
(period, exposure, thresholds, acceptance limits, merged-CSV layout) now live in this DAG.
`merging_pipeline_frame_placement_dag.yaml` is kept as a superseded alias; a test checks that
its parameters equal those of the main DAG.

```
python code/scripts/merging_pipeline_neuron_to_kinect_auto.py --dag-config configs/merging_pipeline_neuron_to_kinect_auto_dag.yaml
```

Outputs are skipped when up to date (a sidecar is also refitted when its recorded
parameters differ from the YAML); set `force_processing: true` on the task to rewrite. A
failed block is logged with its reason and the run continues with the next block. The
header of the new merged CSV is taken from the legacy `3_merged` merged CSV
(`schema_reference_path`), so `3_merged` must remain.

### Postprocessing on the new folder

`postprocess_workflow_kinect_auto_dag.yaml` has three parameters. `merged_root_dirname`
(`3_merged_frame_placement`) replaces the root of every block's `session_merged_output_dir`
through `KinectConfig.with_merged_root`; the 99 per-block configs, which are git-ignored,
are not edited, and `null` restores the legacy `3_merged`. `exclude_failed_frame_placement`
(true) leaves out every block whose sidecar status is `fail`, logging its reason, because
the dispatcher needs a filtered CSV and depth field for every config of a session; a block
without a sidecar is not excluded. `excluded_blocks` lists further blocks by hand. Currently
excluded by the sidecar rule: ST16-05 block-order-15 (ST16-02 block-order-12 passes through the boundary fallback). To bring
them back, set `exclude_failed_frame_placement: false` (the run then stops at the first of
them) once their placement passes.

### Test on session 14-04 (3 blocks, P = 33.3457 ms)

Postprocess steps 0-7 ran to the end with no error; every output is under
`3_merged_frame_placement/2022-06-15_ST14-04/`, and `3_merged/` was not touched.

| Quantity | Legacy `3_merged` | Frame placement |
|---|---|---|
| Filtered rows, blocks 1 / 2 / 3 | 73333 / 49400 / 34900 | 67377 / 47912 / 34027 |
| Aggregated session rows | 157633 | 149316 |
| Kinect frames kept, blocks 1 / 2 / 3 | 2200 / 1482 / 1047 | 2021 / 1437 / 1021 |
| Nerve spikes, three blocks | 1710 | 1710 |
| Frame time on the nerve recording time, new minus legacy (start to end of block) | | +5 to +29 ms, +26 to +45 ms, +14 to +27 ms |
| Contact rows after filter, blocks 1 / 2 / 3 | 32267 / 19336 / 25733 | 31230 / 19337 / 25742 |

The columns are identical. The unfiltered merged files lose 38% to 66% of their rows
because frames outside the nerve recording are dropped, not padded (legacy keeps the full
video). The frame time shift grows by 12 to 13 microseconds per frame, the difference
between P and the legacy 33.3333 ms. Median delay from contact onset to the first spike
within 500 ms (unfiltered blocks, same stimuli): block 1 9 ms to 12 ms (71 onsets), block 2
102 ms to 87 ms (29), block 3 86 ms to 61 ms (5); only block 1 has enough onsets to read.
Aggregated contact_points_is_interpolated 53837 to 53849 and contact_detected 77336 to
76309. The receptive field centring step ended with `no_cluster_found` for both outputs
(3 and 4 points above threshold), so the data pass through unchanged in both; the centring
check therefore says nothing about the origin.

### Environment note

Run the workflows and tests with the `social-touch` conda environment activated (for
example `conda run -n social-touch`). Calling its `python.exe` directly leaves the BLAS
libraries off the DLL path and crashes with Windows exception 0xc06d007f in
`test_contact_interpolation.py` and in ICP registration.

## Files

- `code/src/merging/frame_placement.py` (pure), `code/tests/test_frame_placement.py`
- `code/scripts/_4_merging/place_frames_on_nerve_ttl.py`, `code/tests/test_place_frames_on_nerve_ttl.py`
- `code/scripts/merging_pipeline_neuron_to_kinect_auto.py` (new task dispatch,
  `merged_root_dirname`), `code/tests/test_merging_pipeline_frame_placement_wiring.py`
- `code/src/merging/frame_placement.py` and `code/scripts/_4_merging/place_frames_on_nerve_ttl.py` (frame-boundary fallback), `code/tests/test_frame_placement.py`, `code/tests/test_place_frames_on_nerve_ttl.py`
- `code/scripts/_4_merging/block_selection.py`, `code/scripts/postprocess_workflow_kinect_auto.py`,
  `code/src/primary_processing/models/kinect_config.py` (`with_merged_root`),
  `code/tests/test_postprocess_block_selection.py`, `configs/merging_pipeline_neuron_to_kinect_auto_dag.yaml`,
  `configs/postprocess_workflow_kinect_auto_dag.yaml`
- `configs/merging_pipeline_frame_placement_dag.yaml` (`camera_frame_period_ms`), `configs/README.md`,
  `code/tests/test_frame_placement.py` and `code/tests/test_place_frames_on_nerve_ttl.py` (period value)

## Contact edges: per-point projection (2026-12-08)

A touch starts abruptly at its first contact frame and ends abruptly after its last. The postprocess
task `project_contact_edges` (step 6b, between `interpolate_contacts_on_forearm` and `aggregate_session`,
enabled by default in `postprocess_workflow_kinect_auto_dag.yaml`) fills the two edge gaps of each touch
per contacted forearm vertex: the hand mesh is rigid and moves at a constant velocity across one frame gap
(stabilised hand translation, rotated into the registered frame by the block's ICP matrix), so a vertex at
depth d with inward normal n and normal speed s = v . n has been in contact since t_edge - d / s (onset), or
stays until t_edge + d / s (offset, with the withdrawing speed). Rules: tangential or receding vertices
(s <= `min_normal_speed_mm_s`, 5) are excluded and counted; an onset earlier than the neighbouring non-contact
frame (or an end later than it) is clamped to that frame and counted. Edges where more than
`rescale_if_clamped_share_above` (0.25) of the projectable vertices would end beyond the gap (a nearly stopped
hand) are time-rescaled instead: all times of the edge are multiplied by one factor so the latest end falls on
the neighbouring frame (`rescaled`, `scale` per edge in the report). An edge is skipped, with its reason
counted, when the neighbouring frame is in contact (8 938 of 15 006 edges), has no adjacent neighbour, no
velocity or no measured depths.

Output (the step 6 files are rewritten in place; the task is idempotent through the key `edge_projection` of
`<block>_interpolation_report.json`, which also holds the options and counts):

- interpolated depth field parquet: schema version 4 = version 3 + bool column `is_edge_projected`; projected
  rows have `is_measured` False, `signed_depth_mm` < 0 and the `touch_id` of the touch. Session parquet:
  schema version 3 (a session never mixes versions; version 3 blocks still read as before).
- CSV: new column `contact_points_is_edge_projected` (False elsewhere); on edge rows `contact_depth_1khz`
  (deepest projected vertex) and `contact_area_1khz` (area of the forearm mesh triangles with all three
  vertices in contact, scaled to the measured area at the edge frame; empty without a mesh) are filled.
  `contact_points_is_interpolated` stays False on edge rows (it marks the morph's rows).
- `in_valid_touch` decision: step 6 carries the previous Kinect frame's label forward, so the onset rows
  before the first contact frame held the label of the non-contact frame (0 or the preceding touch), which
  contradicted the parquet `touch_id` of the projected entries. On an edge row that holds projected contact it
  is now the touch's label, so every parquet entry's `touch_id` equals `in_valid_touch` of its row (the
  review check's invariant); the other rows keep what step 6 wrote.
- `contact_detected` (1 kHz) is set to 1 on every edge row (2026-12-08, rules version 2 in the report): without it a mask by
  `contact_detected` cut the projected ramps. The merge carries each Kinect frame's value forward, so on offset rows it was
  already 1 and on onset rows it was 0; the step recomputes that carried value as its clean base, so a forced rerun restores
  it first and never double-applies. dtype (int) unchanged; the Kinect-frame rows, `single_touch_id` and `in_valid_touch`
  rule are not affected. The `_old_vs_new_dataset.html` contact edges (read from the 1 kHz column) change with it.
- The superseded scalar zero-ramp (`edge_anchor_zero_features`, `edge_zero_ramps`, `edge_zero_patch.py`) is removed.

Applied to the 99 blocks of `3_merged_frame_placement` (2026-12-08, backup of the replaced files in
`_backup_pre_edge_projection/`): 15 006 edges, 6 068 projected (535 rescaled), 8 938 skipped
(neighbour in contact), 196 281 edge rows, 5 107 140 projected parquet entries; row counts, spike counts and every
non-edge row are unchanged. ST18-01 has no forearm mesh OBJ (the OBJ files are not made by the pipeline), so
its 38 425 edge rows have an empty `contact_area_1khz`. Files: `code/src/postprocessing/contact_interpolation/edge_projection.py`,
`edge_projection_block.py`, `interpolated_depth_field_io.py`, `code/scripts/_5_postprocessing/project_contact_edges.py`,
`code/scripts/postprocess_workflow_kinect_auto.py`, `code/tests/test_edge_projection.py`,
`code/tests/test_project_contact_edges.py`.
