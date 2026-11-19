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
- `P` = 33.3446 ms, one shared value: 338.3 ppm above the nominal 33.3333 ms
  (inverse-variance mean over 55 blocks of the prototype measurements; the per-block
  rate was compatible with one value, homogeneity chi-square p = 0.93).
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
about 32 ppm short (`P` was measured with uncorrected sub-frame times). `P` is unchanged
pending that decision.

Run 1 (`E` = 33.33 ms, uncorrected; per-block summary kept in
`3_merged_frame_placement/_run1_summary.csv`): 59 pass, 37 warn, 3 fail. Median residual
SD 4.70 ms; median on / off residual means +3.97 / -4.08 ms. Usable edges per block (both
runs): min 0, median 8, max 25. 96 merged CSVs written.

TTL edges fall inside the frame interval implied by the new `led_on` placement for a
mean 98.9% of paired edges per block (run 2), against 81.3% for the existing merge. Against the
existing merge lag the new frame-0 time is a median +7.4 ms later, and the last frame a
median +36.0 ms later (drift of the nominal period over a block).

Failed blocks (no merged CSV; the run reports them):

| Block | Run 2 | Run 1 |
|---|---|---|
| ST16-02 block-order-12 | fail: 0 usable edges (10 of 14 LED edges have no partly lit frame, 4 too few clean frames) | fail, same |
| ST16-05 block-order-15 | fail: residual SD 23.9 ms over 2 usable edges (on mean -16.9 ms, off mean +16.9 ms) | fail, SD 16.9 ms |
| ST18-01 block-order-16 | pass: SD 2.1 ms over 2 usable edges | fail, SD 8.7 ms |

### How to rerun

From the repository root, with the session configs in `configs/kinect_configs`:

```
python code/scripts/merging_pipeline_neuron_to_kinect_auto.py --dag-config configs/merging_pipeline_frame_placement_dag.yaml
```

Tasks: `place_frames_on_nerve_ttl` (replaces `unify_dataset`), then
`filter_by_neural_quality` and `filter_contact_depth_field_by_neural_quality`, both
unchanged. Outputs are skipped when up to date (a sidecar is also refitted when its
recorded parameters differ from the YAML); set `force_processing: true` on the task to
rewrite. A failed block is logged with its reason and the run continues with the next
block. The code path is `merged_root_dirname` (read in `resolve_filenames`): the
existing DAG has no such key and keeps `3_merged`.

### Postprocessing on the new folder (by code reading; not run)

Postprocessing reads each block from `<session_merged_output_dir>/blocks_filtered/` and
writes every step output beside it. Pointing a session at the new folder is a config
value: in each session's kinect config set `session_merged_output_dir` to
`3_merged_frame_placement/<session>` (no code change). Sessions with a failed block
(ST16-02, ST16-05, ST18-01) need that block removed from the postprocess `kinect_configs`
selection first, since the postprocess dispatcher requires a filtered CSV and depth field
for every config of a session. See the knowledge-base note for the step-6 and depth-field
reasoning. The downstream chain has not been run on the new folder.

## Files

- `code/src/merging/frame_placement.py` (pure), `code/tests/test_frame_placement.py`
- `code/scripts/_4_merging/place_frames_on_nerve_ttl.py`, `code/tests/test_place_frames_on_nerve_ttl.py`
- `code/scripts/merging_pipeline_neuron_to_kinect_auto.py` (new task dispatch,
  `merged_root_dirname`), `code/tests/test_merging_pipeline_frame_placement_wiring.py`
- `configs/merging_pipeline_frame_placement_dag.yaml`, `configs/README.md`
