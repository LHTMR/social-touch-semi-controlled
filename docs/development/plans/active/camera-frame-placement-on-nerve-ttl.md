# Plan: Camera frame placement on the nerve TTL

**Date:** 2026-11-19
**Author:** Basil Duvernoy
**Status:** In Progress
**Base Branch:** `fix/camera-nerve-time-alignment`
**Branch:** `feature/camera-frame-placement-on-nerve-ttl`

---

## Overview

Place every camera frame on the nerve clock from the LED-versus-TTL edge residuals instead of the current
`int(k*33.33)` row mapping plus one 10 ms-grid cross-correlation lag. The nerve TTL is the fixed reference; only
the video frame times change. Per block one offset `a` is fitted by least squares over all paired LED edges
(both polarities) using sub-frame edge positions from partly lit frames and one shared, measured frame period.
Output goes to a new folder; existing merged data is untouched.

## Problem Statement

- `merge_neural_and_kinect_data.py` puts frame k on row `int(k*33.33)` (nominal period, truncated), forward-fills
  `led_on`, and estimates one lag by cross-correlating the binary TTLs on a 10 ms grid; if the lag ratio is high it
  falls back to contact area, then to `lag = 0` silently (`success=False` only in the report).
- LED state is a whole-frame flag (`led_blinking_analyzer.py`: `green_levels` = max green over LED pixels, `led_on` by GMM,
  time from nominal fps), so each edge is known only to one frame (33 ms).
- Prototype measurements: the camera period is longer than nominal (33.3446 ms, 338.3 ppm, over 55 blocks with the prototype's older
  edge model; refitted under the current edge model, 33.3457 ms, 343.7 ppm, see Phase 6), so a nominal-period placement drifts about 0.4 ms/s; frame-held residuals have SD
  about 15 ms against about 3-5 ms with sub-frame edges; on-edges and off-edges of the frame-held method differ by about 20 ms.
- `adjust_nerve_conduction_velocity.py:53` truncates the conduction lag with `int()` (up to 1 sample bias).

## Goals

### In Scope
1. Pure functions: robust LED normalisation, lit fraction per transition frame, edge extraction, edge pairing,
   one-parameter offset fit with diagnostics (Phase 1).
2. Per-block offset fit with fail-fast checks and a sidecar (Phase 2).
3. New merge output writer: nerve-driven 1 kHz rows, interpolated/held camera columns, conduction lag rounded
   to nearest sample, written to `3_merged_frame_placement/` (Phase 3).
4. Pipeline wiring (new DAG, shared config values), downstream postprocess run on the new folder, docs (Phase 4).

### Out of Scope
- Any change to the existing merge, `3_merged/`, or the existing conduction-lag step (`int()` stays there).
- Fitting a per-block or per-session frame period (one shared value only).
- Using edges without a partly lit frame (flagged decision D1; default excluded, not implemented).
- Re-deriving LED states, re-encoding the ROI clip, new statistics beyond the per-block acceptance check.

## Success Criteria

- [x] Every block of the 11 sessions either writes output and a sidecar, or the run raises listing every failed block with its reason (no default lag, no skipped block). (Phase 3 run: 96 written, 3 listed.)
- [x] Synthetic tests recover a known `a` to within 0.5 ms (noise-free) for a known period and exposure.
- [x] Per block (R2, resolved): fail only at 0 usable edges or residual SD >= 8 ms (`max_residual_sd_ms`, `min_usable_edges: 1`); SD in [5, 8) ms is a logged warning (`warn_residual_sd_ms`); on and off residual means reported (thresholds in config). Supersedes "n >= 3, SD < 5 ms".
- [x] `3_merged/` byte-identical before and after (hash check in the dry run and the Phase 3 run).
- [ ] Postprocess steps run on the new folder and finish without code changes to their algorithms. Deferred by user decision (no downstream run in this plan); Phase 4.2 / 4.3 establish by code reading that no code change is needed and which config value is the switch.

## Definitions

- **Frame time T_k:** nerve-clock time of the middle of the exposure of frame k, `T_k = a + k*P`. Convention: Azure Kinect device
  timestamp = mid-point of exposure (`k4a.h`, SDK 1.4). `k` is the frame index (0-based, contiguous; a gap raises).
- **P:** shared frame period, 33.3457 ms since Phase 6 (was 33.3446 ms; config value with provenance, see below). **E:** exposure window length used for edge
  placement, 28.4 ms since Phase 5 (config; calibration fitted from nerve TTL pulse durations, 95% CI 27.6-29.2; was 33.33 ms).
- **Normalised LED signal r:** ROI mean of gamma-linearised green (gamma 2.2) per frame, then
  `(x - off_level) / (on_level - off_level)` with block robust levels: `off_level` = median of frames with `led_on == 0`, `on_level` = median
  of frames with `led_on == 1`. Never min/max (see risk R1).
- **Glitch frame:** isolated frame with `r > 1 + K*1` whose both neighbours are below that value (K = 1, config). Listed in the sidecar
  (frame index, value), never silently removed. A glitch inside `j-2..j+1` of an edge excludes that edge (reason `glitch`).
- **Transition pair (j-1, j):** frames around a `led_on` flip. **Local levels:** per edge, median of up to 6 clean frames before and after the pair
  (state-consistent with `led_on`, at least 3 each side), in normalised units.
- **Lit fraction f:** `(r_k - off_local) / (on_local - off_local)` of the transition frame k, accepted only if `0.1 < f < 0.9` for exactly one
  of the two frames of the pair ("single"). Zero such frames = class `none`; two = `double`; both are excluded.
- **Edge contrast:** `on_local - off_local` in normalised units; edge excluded if below 0.3 (logged per edge with its value).
- **LED edge time (nerve clock):** on-edge `T_k + (0.5 - f)*E`; off-edge `T_k + (f - 0.5)*E`, with `f` replaced by `f**g` (`lit_fraction_exponent` g = 1.595) since Phase 5. **TTL edge time:** time of the first nerve
  sample in the new `TTL_Aut` state; an edge adjacent to a NaN sample is not an edge.
- **Paired edge:** a TTL edge and the nearest same-polarity LED edge within 100 ms after coarse placement; no LED edge used twice (asserted).
- **Residual:** TTL edge time minus (`a + k*P` + sub-frame term) after the fit. **Usable edge:** paired, class "single", contrast >= 0.3, no glitch, no NaN.

---

## Technical Design

### Approach

Per block (all in nerve-clock milliseconds):
1. Read the unified camera CSV (30 Hz), the nerve CSV (1 kHz, pre-conduction-adjustment) and the LED ROI clip.
2. Compute `r`, robust levels, edges, f, per-edge classes.
3. Coarse placement: reuse the existing `get_correlation` on the TTL pair, TTL branch only; a high lag ratio raises (the contact-area
   fallback and the `lag = 0` fallback are not used). Used only to pair edges.
4. Offset fit: with `P` fixed, residual_i = ttl_i - (k_i*P + s_i) where s_i is the sub-frame term; `a` = mean of residual_i (the OLS solution
   for one intercept over both polarities). Refit once after re-pairing with the refined `a`.
5. Checks (all config): n >= 3, residual SD < 5 ms, report on and off residual means and their difference. Any failing block is recorded,
   the other blocks continue, and the run raises at the end listing every failed block (no output for a failed block).
6. Resample camera columns onto the nerve rows; shift nerve spikes/frequency by the rounded conduction lag; write CSV + sidecar.

Why a shared fixed P: the prototype per-block rate was compatible with one value (homogeneity chi-square p = 0.93, 55 blocks); fitting
rate per block costs one more parameter against 4-31 edges per block and 44 of 99 blocks had fewer than 6 usable edges (that count predates the robust normalisation of R1).

### Alternatives Considered

| Approach | Pros | Cons | Decision |
|----------|------|------|----------|
| One offset per block, shared P, sub-frame edges | 1 parameter; works with 3+ edges; on/off bias cancels | Needs P measured once; ppm error in P becomes drift | Chosen |
| Per-block offset and rate | Absorbs block-specific drift | Needs >= 6 edges (prototype failed 43 blocks); noisy rate | Rejected |
| Keep cross-correlation lag (10 ms grid) | No new code | 2.9 ms grid SD, nominal period drift, silent fallbacks | Rejected |
| Include edges without a partly lit frame (centre between frames, `T_N - P/2`) | More edges per block | Prototype: adding them shifted the rate; effect on offset alone untested | Open, D1 (default exclude) |
| Max-over-pixels green signal | Already stored | Saturates; only 28% of edges have a partly lit frame vs 67% with ROI mean | Rejected |

### Architecture & Module Contracts

| Module / layer | Responsibility | Inputs -> Outputs | Must NOT know about |
|----------------|----------------|-------------------|---------------------|
| `code/src/merging/frame_placement.py` (new, pure) | LED normalisation, glitch listing, edge classes and f, TTL edges, pairing, offset fit, acceptance record | arrays + params dataclass -> edge table, `BlockFit` (a, n, SD, on/off means, period, glitches) | file paths, pandas files, video decoding, DAG, session/neuron names |
| `code/src/merging/frame_resampling.py` (new, pure) | Interpolate / hold camera columns onto nerve times; round conduction lag | frame times, column arrays, nerve times, column-kind lists -> arrays; `conduction_lag_samples(lag_s, fs)` | the fit, LED signals, paths |
| `code/scripts/_4_merging/place_frames_on_nerve_ttl.py` (new, I/O task) | Read files, decode ROI clip, call the pure modules, write CSV + sidecar, collect failures | paths + params -> output CSV, sidecar CSV | the cross-correlation internals (imports `get_correlation` only), the existing merge output |
| `merging_pipeline_neuron_to_kinect_auto.py` (modified) | Dispatch the new task in a new DAG | DAG + session config -> task call | the fit |
| `configs/merging_pipeline_frame_placement_dag.yaml` (new) | All parameters and the output root name | - | - |

Config block (no literals in code; values and provenance in YAML comments):

```yaml
parameters:
  merged_root_dirname: 3_merged_frame_placement
  camera_frame_period_ms: 33.3457   # 343.7 ppm above nominal 33.3333; inverse-variance pooled period refitted under the current edge model (was 33.3446 from the older edge model)
  exposure_ms: 33.33                # E; prototype regression slope 32.7 ms [29.4, 36.4]
  gamma: 2.2
  lit_fraction_bounds: [0.1, 0.9]
  min_edge_contrast: 0.3
  glitch_factor: 1.0
  pairing_window_ms: 100
  min_usable_edges: 3               # 1 is enough to solve a; 3 leaves 2 dof for the residual SD
  max_residual_sd_ms: 5
  continuous_columns: [...]         # exact lists written in Phase 3 from the real unified CSV
  label_columns: [...]              # a column in neither list raises
```

Pipeline-engineering notes: new stage is a pure-core / thin-I/O split; idempotency via the existing `should_process_task`; nothing is
overwritten without `force_processing`; provenance (P, E, thresholds, git-independent) is written into every sidecar row.

---

## Implementation Plan

### Phase 1: Pure edge model and offset fit
**Started:** 2026-11-19
**Completed:** 2026-11-19 18:17
**Goal:** tested pure functions, no I/O.

- [x] 1.1 `robust_levels`, `normalise_led`, `list_glitch_frames`
- [x] 1.2 `classify_transitions` (per edge: class, local levels, contrast, f, frame k, reason)
- [x] 1.3 `ttl_edges` (NaN-adjacent samples are not edges), `pair_edges` (nearest same polarity, window, no reuse)
- [x] 1.4 `fit_offset` -> `BlockFit`; `evaluate_acceptance` per R2 (fail: 0 usable edges, fewer than `min_usable_edges`, or SD >= `max_residual_sd_ms`; warning: SD >= `warn_residual_sd_ms`; on/off means, their difference, residual-vs-time slope and SE)
- [x] 1.5 `conduction_lag_samples` = `round(fs*lag_s)` (moved here from 3.3 by D2)

**Files Modified:** `code/src/merging/frame_placement.py` (new), `code/tests/test_frame_placement.py` (new)
**Dependencies:** None

### Phase 2: Per-block fit task and sidecar
**Started:** 2026-11-19
**Completed:** 2026-11-19 18:28
**Goal:** run the fit over real blocks and write sidecars, no merged output yet (also the dry run that validates thresholds).

- [x] 2.1 Read unified CSV, nerve CSV, ROI clip (`<block>_LED_roi.mp4` beside the LED CSV; frame count must equal the CSV frame count or raise); decode with the repo's existing video reader
- [x] 2.2 Coarse placement via existing `get_correlation` (TTL only, raise on high lag ratio); fit; collect failures; raise listing all of them after the loop
- [x] 2.3 Sidecar row per block: `a_ms`, `n_edges_used`, class counts, `residual_sd_ms`, `on_residual_mean_ms`, `off_residual_mean_ms`, `period_ms`, `exposure_ms`, glitch frames, status
- [x] 2.4 Dry run on all 11 sessions; record pass/fail table and the number of usable edges per block (acceptance threshold review, see R2)

**Dry run (2.4), 99 blocks of 11 sessions:** 59 pass, 37 warn (34 residual SD in [5, 8) ms, 5 residual-slope alerts, some blocks both), 3 fail; the run raised listing the 3 failures (D4):
- ST16-02 block-order-12: 0 usable edges (10 of 14 LED edges have no partly lit frame, 4 too few clean frames).
- ST16-05 block-order-15: residual SD 16.93 ms over 2 usable edges (on mean -12.0 ms, off mean +12.0 ms).
- ST18-01 block-order-16: residual SD 8.67 ms over 2 usable edges (20 LED edges against 10 TTL edges, 11 low contrast).

Median residual SD 4.70 ms; median on / off residual means +3.97 / -4.08 ms (on minus off 8.3 ms). Usable edges per block min 0, median 8, max 25.
Against the existing merge lag (TTL branch reproduced, no block used its fallback): the new frame-0 time minus the old one has median +7.4 ms
(range -8.7 to +26.0 ms) and, at the last frame, median +36.0 ms (range +4.5 to +61.7 ms), the drift of the nominal period over a block.
`3_merged/` unchanged (listing of all 2646 files with size and mtime identical; SHA-256 of one `blocks_merged` CSV per session identical).
Sidecars: `3_merged_frame_placement/<session>/frame_placement/<session>_semicontrolled_<block>_frame_placement.csv` (one row per block, failed blocks included).

**Files Modified:** `code/scripts/_4_merging/place_frames_on_nerve_ttl.py` (new), `code/scripts/_4_merging/__init__.py`, `configs/merging_pipeline_frame_placement_dag.yaml` (new), `code/src/merging/frame_placement.py` (coarse-placement helpers `led_state_on_sample_grid`, `coarse_offset_from_lag`), `code/tests/test_frame_placement.py`, `code/tests/test_place_frames_on_nerve_ttl.py` (new)
**Dependencies:** Phase 1

### Phase 3: New merge output writer and resampling
**Started:** 2026-11-19 18:32
**Completed:** 2026-11-19 18:41
**Goal:** write `3_merged_frame_placement/<session>/blocks_merged/<same file name>` with the same columns.

Tasks 3.1 and 3.2 (interpolation / holding of camera columns) and `frame_resampling.py` were dropped by D2; 3.3 moved to Phase 1 (1.5). The remaining tasks are worded for the D2 layout.

- [x] 3.1 (dropped by D2) ~~`interpolate_continuous`~~
- [x] 3.2 (dropped by D2) ~~`hold_label`~~
- [x] 3.3 `conduction_lag_samples` = `round(fs*lag_s)` (done in 1.5); `advance_by_samples` (same shift as the conduction step, pure, tested)
- [x] 3.4 Existing row layout on the nerve clock: `place_frames_on_sample_rows` puts frame k on the nerve row nearest `a + k*P` (`nearest_sample_rows`, actual sample times); rows are the nerve samples from the first placed frame up to the row of `a + n*P` (exclusive), never padded; frames outside the nerve recording are dropped and counted. Camera columns sit on frame rows only, `led_on` and `contact_detected` forward-filled as integers (config `forward_filled_columns`), as in the existing merge. `time_nerve` = nerve clock (s), `time` = seconds from the first row, `time_kinect` = camera time on frame rows (D2: not interpolated). `Nerve_TTL` unshifted; `Nerve_spike` / `Nerve_freq` read from the pre-adjustment nerve CSV and moved earlier by the rounded conduction lag from the unit metadata (config `nerve_metadata_csv`, same file and formula as `adjust_nerve_conduction_velocity.py`)
- [x] 3.5 Column check against the existing merged CSV of the same block (header only): names and order equal, else the block fails (listed); failed blocks write no merged CSV

**Run (all 99 blocks, 2.3 min, sidecars reused):** 96 merged CSVs written to `3_merged_frame_placement/<session>/blocks_merged/`; the same 3 blocks as the dry run fail (ST16-02 b12 0 usable edges, ST16-05 b15 SD 16.9 ms, ST18-01 b16 SD 8.7 ms) and get no merged CSV. All 96 headers equal the existing merged CSVs. Frame rows within 0.51 ms of `a + k*P` (nearest-sample quantisation). Conduction: in the 53 blocks where rounding equals truncation, `Nerve_spike` equals the adjusted nerve CSV exactly; in the other 43 it equals it shifted by one sample. TTL edges inside the frame interval implied by the new `led_on` placement (`[T_{j-1} - E/2, T_j + E/2]`): mean 98.9% of paired edges per block, against 81.3% for the existing merge (run 2, with the lit-fraction correction; the first run with the uncorrected fraction gave 99.1% against 83.3%). `3_merged/` unchanged (2646 files, size and mtime identical; SHA-256 of one merged CSV per session identical).
Frames outside the nerve recording are dropped: 37 blocks lose frames, 47626 after the nerve end (the existing merge kept them with NaN nerve columns; up to 72.8 s per block) and 157 before the nerve start (ST14-02 b1: 11, ST14-04 b1: 146; the existing merge zero-padded the nerve columns there). The output starts at the first placed frame; no padding row leaks in.

**Files Modified:** `code/src/merging/frame_placement.py` (`nearest_sample_rows`, `place_frames_on_sample_rows`, `FrameRowPlacement`, `advance_by_samples`), `code/tests/test_frame_placement.py`, `code/scripts/_4_merging/place_frames_on_nerve_ttl.py` (`MergedOutputConfig`, `MergedBlockFiles`, `assemble_merged_block`, `write_merged_block`, `check_merged_columns`, `read_conduction_lag_s`), `code/scripts/_4_merging/__init__.py`, `code/tests/test_place_frames_on_nerve_ttl.py`, `configs/merging_pipeline_frame_placement_dag.yaml`
**Dependencies:** Phase 2

### Phase 4: Pipeline wiring, downstream run, docs
**Started:** 2026-11-19 18:46
**Completed:** 2026-11-19 18:46
**Goal:** one command produces the new folder through filter; postprocess reads it by a config switch (downstream run deferred by the user).

- [x] 4.1 `merging_pipeline_neuron_to_kinect_auto.py`: task `place_frames_on_nerve_ttl` replaces `unify_dataset` in the new DAG; `filter_by_neural_quality` and `filter_contact_depth_field_by_neural_quality` run unchanged on the new root (`merged_root_dirname` read once in `resolve_filenames`; the existing DAG has no such key and keeps `3_merged`). Checked by wiring tests that dispatch both DAGs with recorder flows in a child interpreter (no file writes outside `tmp_path`).
- [x] 4.2 By code reading; run deferred. Establish what postprocess steps 0-7 read from the session directory and document the exact switch (the per-session config value `session_merged_output_dir`; a config switch alone suffices, no code change). Result in the changelog and the knowledge-base note.
- [x] 4.3 By code reading; run deferred. Verify the downstream gate (D2): step 6 locates anchors by Kinect-frame rows (`frame_index`) and the depth-field filter keys on `frame_index`; both work with the kept row layout.
- [x] 4.4 Changelog, knowledge-base note (+ index row), configs README row

**Files Modified:** `code/scripts/merging_pipeline_neuron_to_kinect_auto.py`, `code/tests/test_merging_pipeline_frame_placement_wiring.py` (new), `configs/merging_pipeline_frame_placement_dag.yaml`, `docs/changelogs/camera-frame-placement-on-nerve-ttl.md` (new), `docs/development/knowledge-base/note-camera-frame-placement-on-nerve-ttl.md` (new) + index row, `configs/README.md`
**Dependencies:** Phase 3

### Phase 5: Brightness-to-time correction
**Started:** 2026-11-19 19:00
**Completed:** 2026-11-19 19:06
**Goal:** convert the lit fraction of a partly lit frame to time with a calibration fitted from nerve TTL pulse durations, then rerun the merge for all blocks.

- [x] 5.1 Correct the measured lit fraction before converting it to time: `f_true = f_meas ** g` (same g for on and off edges; on: lit part is the end of the exposure, off: lit part is the start)
- [x] 5.2 Config values with provenance: g = 1.595 (95% CI 1.568-1.624) and exposure E = 28.4 ms (95% CI 27.6-29.2), replacing E = 33.33 ms; fitted from 281 pulses with both edges partly lit over 87 blocks. Any edge window that uses E uses the same value
- [x] 5.3 Unit tests on synthetic data: known edge time -> brightness through the inverse correction -> recovered edge time within tolerance
- [x] 5.4 Save the first run's per-block summary (status, residual SD, on/off residual means) to `3_merged_frame_placement/_run1_summary.csv`, then rerun the merge for all blocks into `3_merged_frame_placement/`

**Run 2 (all 99 blocks, 3.1 min, every sidecar refitted):** 50 pass, 47 warn, 2 fail (run 1: 59 / 37 / 3). Median residual SD 1.43 ms (run 1: 4.70); median on / off residual means 0.00 / 0.00 ms (run 1: +3.97 / -4.08). 97 merged CSVs written. Failures: ST16-02 b12 still 0 usable edges; ST16-05 b15 SD 23.9 ms over 2 edges (run 1: 16.9); ST18-01 b16 now passes (SD 2.1 ms over 2 edges). All 47 warnings are residual-vs-time slopes beyond 2 SE (no SD warning): median slope +0.036 ms/s, inverse-variance mean +0.032 ms/s, positive in 83% of blocks, i.e. the shared P looks about 32 ppm short once the sub-frame times are corrected; P changed in Phase 6 (user decision). `a` moved by a median -0.10 ms (5th-95th percentile -1.67 to +1.09). `3_merged/` unchanged (2646 files, size and mtime identical; SHA-256 of one merged CSV per session identical).

**Files Modified:** `code/src/merging/frame_placement.py` (`corrected_lit_fraction`, `subframe_edge_offset_ms`, `lit_fraction_exponent`), `code/tests/test_frame_placement.py`, `code/tests/test_place_frames_on_nerve_ttl.py`, `code/tests/test_merging_pipeline_frame_placement_wiring.py`, `code/scripts/_4_merging/place_frames_on_nerve_ttl.py`, `configs/merging_pipeline_frame_placement_dag.yaml`, changelog and knowledge-base note
**Dependencies:** Phase 4

### Phase 6: Shared period refitted under the current edge model

The shared period 33.3446 ms came from the prototype's older edge model (exposure equal to the full frame, no lit-fraction correction) and was not refitted when `E` = 28.4 ms and `g` = 1.595 were added. Phase 6 changes only `P`; the edge model, the per-block offset fit and the global (not per-session) brightness values stay as they are.

- [x] 6.1 Set `camera_frame_period_ms` to 33.3457 in the DAG config (pooled period refitted under the current edge model, +/- 0.00004; 343.7 ppm above nominal); update the tests that assert the period
- [x] 6.2 Back up the per-block sidecars of the 33.3446 ms run to `3_merged_frame_placement/_backup_P33.3446_sidecars/<session>/`, then rerun the DAG (all 99 blocks, 11 sessions, including the two filter tasks; every sidecar refitted because its recorded period differs from the YAML)

Evidence: on held-out edges (91 blocks, about 890 nerve TTL edges) the share inside the predicted exposure window goes from 98.4% to 98.8% and the root-mean-square error from 1.90 to 1.63 ms; the refitted value is better in 70 of 91 blocks. A separate frame period per video was tested and rejected: it overfits blocks with few edges (9 blocks above 8 ms). The old merge used 33.3333 ms per frame, which explains its drift of about 20 ms late in videos.

**Run 3 (all 99 blocks, about 6 min):** 82 pass, 15 warn, 2 fail (run 2: 50 / 47 / 2). Failures unchanged: ST16-02 b12 (0 usable edges) and ST16-05 b15 (SD 22.9 ms over 2 edges, was 23.9). Warnings: 14 slopes beyond 2 SE (run 2: 47) and 1 SD warning (ST14-01 b8, 5.29 ms). Residual slope median +0.003 ms/s (run 2: +0.036), positive in 56% of blocks (run 2: 83%). Median residual SD 1.17 ms (run 2: 1.43). `a` moved by a median -1.03 ms (range -2.08 to -0.06), the last frame of a block by a median +1.6 ms (range +0.6 to +3.1). TTL edges inside the predicted frame interval: 99.0% (1458 of 1472) before and after. 97 merged CSVs written. The four ST13-01 sidecars (blocks 1 to 4) backed up before the run were still in an older column layout and are left out of the before/after comparison.

**Files Modified:** `configs/merging_pipeline_frame_placement_dag.yaml`, `code/tests/test_frame_placement.py`, `code/tests/test_place_frames_on_nerve_ttl.py`, changelog and knowledge-base note
**Dependencies:** Phase 5

---

### Phase 7: Main pipeline on frame placement, postprocess on the new folder
**Goal:** the main merge workflow produces the new folder by default; postprocess reads it; 14-04 tested end to end.

- [x] 7.1 `merge_method: frame_placement | legacy` in `merging_pipeline_neuron_to_kinect_auto_dag.yaml` (default frame_placement; the legacy method keeps `3_merged` and ignores `merged_root_dirname`). The separate frame placement DAG is kept as a superseded alias; a test checks equal parameters.
- [x] 7.2 Postprocess redirect: `merged_root_dirname` in the postprocess DAG, applied by `KinectConfig.with_merged_root`; the 99 git-ignored per-block configs are not edited.
- [x] 7.3 Exclusion of blocks whose sidecar status is `fail` (`exclude_failed_frame_placement`) and a manual `excluded_blocks` list; currently ST16-02 block 12 and ST16-05 block 15.
- [x] 7.4 Tests: `test_postprocess_block_selection.py` (new), wiring test updated; whole suite 1335 passed, 7 skipped in the activated `social-touch` environment.
- [x] 7.5 Session 14-04 run (steps 0-7, no error) and comparison with `3_merged`: see the changelog. The receptive field centring found no cluster in either output.
- [x] 7.6 All 11 sessions run end to end (merge, filters, steps 0-7): 99 blocks, none excluded, no error; see the changelog.

**Files Modified:** `code/scripts/_4_merging/block_selection.py` (new), `code/scripts/merging_pipeline_neuron_to_kinect_auto.py`, `code/scripts/postprocess_workflow_kinect_auto.py`, `code/src/primary_processing/models/kinect_config.py`, `code/tests/test_postprocess_block_selection.py` (new), `code/tests/test_merging_pipeline_frame_placement_wiring.py`, `code/tests/test_postprocess_contact_interpolation_stage.py`, `configs/merging_pipeline_neuron_to_kinect_auto_dag.yaml`, `configs/postprocess_workflow_kinect_auto_dag.yaml`, `configs/merging_pipeline_frame_placement_dag.yaml`, `configs/README.md`, changelog
**Dependencies:** Phase 6

---

### Phase 8: Frame-boundary fallback
**Goal:** a block with no partly lit frame (LED switches in the gap between exposures) can be placed from boundary-timed edges, so ST16-02 block 12 passes.

- [x] 8.1 `boundary_fallback`, `boundary_fallback_below_subframe_edges` (1), `boundary_min_stable_frames` (3) in the main merge DAG and its alias; `fit_block_placement` runs the unchanged sub-frame fit first and falls back only below the threshold; boundary edges are timed at the midpoint of the exposure gap from P and E.
- [x] 8.2 Edge-quality rule: at least 3 contiguous stable frames on each side (removes the four burst edges; SD 7.67 ms to 3.11 ms on ST16-02 block 12).
- [x] 8.3 Sidecar columns `edge_source`, `n_subframe_edges`, `n_boundary_edges`, `n_boundary_eligible`, `boundary_half_width_ms`, `notes`; acceptance unchanged.
- [x] 8.4 Tests: gap midpoint and uncertainty, fallback trigger and recovery, switch off, stable-frames rule, unchanged block with sub-frame edges (suite 1341 passed, 7 skipped).
- [x] 8.5 ST16-02 rerun (merge and both filters): block 12 pass; the other 14 blocks byte-identical. Postprocess steps 0-7 on ST16-02: see the changelog.

**Files Modified:** `code/src/merging/frame_placement.py`, `code/scripts/_4_merging/place_frames_on_nerve_ttl.py`, `code/tests/test_frame_placement.py`, `code/tests/test_place_frames_on_nerve_ttl.py`, `configs/merging_pipeline_neuron_to_kinect_auto_dag.yaml`, `configs/merging_pipeline_frame_placement_dag.yaml`, changelog and knowledge-base note
**Dependencies:** Phase 7

---

## Testing Plan

### Unit Tests
- [x] Synthetic LED simulated by integrating a square wave over exposure windows with known `a`, `P`, `E`: recovered `a` within 0.5 ms; on and off edges both unbiased
- [x] Robust normalisation: 1-6 white glitch frames (about 4x on level) do not change levels or the contrast of real edges; glitches are listed; a glitch in a pair excludes only that edge
- [x] Classification: single / none / double / low contrast / too few clean frames / NaN, one case each; f at 0.1 and 0.9 boundaries
- [x] Pairing: nearest same polarity, window respected, no LED edge used twice; NaN-adjacent TTL samples are not edges
- [x] Fit (per R2): 0 usable edges fails the block, naming it; SD >= 8 ms fails, SD in [5, 8) ms warns; on/off means reported (replaces "2 edges raises (min 3); SD above 5 ms failed")
- [x] (dropped by D2) ~~Resampling~~: `frame_resampling.py` is not built; row placement (`place_frames_on_sample_rows`, `nearest_sample_rows`) and forward-fill are tested instead
- [x] `conduction_lag_samples(0.0126, 1000) == 13` where `int()` gives 12

### Integration Tests
- [x] Synthetic block files in `tmp_path`: task writes CSV + sidecar, columns equal to the existing merged schema, `3_merged` input untouched
- [x] One failing block among passing ones: others written, final error lists the failing block and reason

### Manual Verification
- [x] Dry run (2.4) table over all blocks; compare the new offsets with the old merge lag per block
- [x] Hash `3_merged/` before and after
- [x] Open one block's new and old CSV together (checked as the share of TTL edges inside the implied frame interval: 98.9% against 81.3%): TTL edge falls inside the expected frame interval

### Edge Cases
- [x] Blocks with a stuck or padded nerve clock at the start (ST14-02 b1, ST14-04 b1 in the old merged output): the nerve-driven path reads the raw nerve CSV, check no padding rows leak in
- [x] Block starting with LED on, or ending mid-transition (boundary edges excluded, counted)

---

### Phase 9 (done): contact edge projection

Per-point projection of the first and last contact frame of each touch into the edge gaps (see the
changelog), reviewed and approved by the user. Wired as the postprocess task `project_contact_edges` (step 6b,
on by default, options in the DAG YAML), rewriting `blocks_contact_interpolated/` in place and idempotent
through the report key `edge_projection`. Applied to the 99 blocks of `3_merged_frame_placement` with a backup
in `_backup_pre_edge_projection/`; step 7 re-run for all 11 sessions. The scalar zero-ramp variant was removed.
Decisions: `in_valid_touch` of an edge row with projected contact = the touch's label; `contact_detected` = 1 on every edge row (report rules_version 2); parquet schema 4 and
session schema 3 are read next to 3 and 2; the mesh OBJ for the area is optional (ST18-01 has none).

- [ ] **Open investigation (to be continued): source of `<session>_forearm_mesh_bpa.obj`.** The edge-row contact
  area step reads `<session>_forearm_mesh_bpa.obj` from the session merged folder
  (`code/scripts/postprocess_workflow_kinect_auto.py:438`); no code in this repository writes that file. Ten
  sessions (ST13-01, 13-02, 13-03, 14-01, 14-02, 14-04, 16-02, 16-03, 16-05, 18-04) have a copy whose vertices
  match the current rf-centred forearm cloud exactly. ST18-01 has no copy (the edge-row contact area is empty
  there). ST15-01 has no rf-centred forearm cloud at all. Options still to decide: add a pipeline step that
  builds the mesh from each session's current cloud, build it only for ST18-01, or leave as is.

## Documentation Plan

- [x] Changelog `docs/changelogs/camera-frame-placement-on-nerve-ttl.md` (method, P and E provenance, output layout, how to rerun)
- [x] Knowledge-base note: conventions (mid-exposure stamp, TTL fixed), normalisation pitfall, why per-block rate is not fitted
- [x] `configs/README.md`: new DAG and parameters
- [x] Inline comments for the sign conventions (on-edge / off-edge formulas)

## Rollback Plan

1. Output is a separate folder: delete `3_merged_frame_placement/` and revert the branch commits (one per phase).
2. No existing data is modified; the existing DAGs and `3_merged/` keep working.
3. Postprocess runs on the new folder write only inside it; revert the config switch to point back at `3_merged`.

## Risks and Mitigations

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| R1: min-max normalisation was dominated by 1-6 isolated corrupted white frames per block, which wrongly excluded 12 blocks (ST18-01 b1,3,4,6,11-15; ST18-04 b2,3,6) as low contrast; the LED itself is clearly visible | Resolved in design | High | Robust block levels (medians of off/on frames), glitch frames listed, per-edge contrast >= 0.3 kept as a logged fail-fast check; with it all 12 blocks had 3-24 usable edges in the prototype. Test with a synthetic glitch case |
| R2: residual SD < 5 ms may fail many blocks: prototype median SD with one pooled intercept was 4.7 ms (35 of 55 under 5 ms), and the on-minus-off gap (median 8.6 ms) inflates it | High | Med | Threshold in config; dry run (2.4) reports the pass rate before wiring; changing the threshold is a user decision, not an implementation choice |
| R3: P error becomes drift (1 ppm = 1 us/s; 50 ppm over a 10 min block = 30 ms) | Med | High | Sidecar reports the residual-vs-time slope per block; a slope beyond 2 standard errors is listed |
| R4: step 6 and the depth-field filter assume anchor rows at the Kinect frames; linear interpolation of contact location columns across touches is not meaningful | High | High | D2 below; Phase 4.3 is a gate |
| R5: ROI clip is lossy MPEG-4; transitions can smear across frames | Low | Low | Documented; edges with class `double` excluded |
| R6: polarity gap (about 8 ms) between on and off residuals has unknown cause | Med | Low | Both polarities pooled so it cancels in `a`; means reported per block |

## Decisions (resolved)

Taken before implementation; they override the flagged defaults below where they differ.

- **D1:** edges without a partly lit frame are excluded and counted; not implemented.
- **D2:** contact and location columns are not linearly interpolated. The new merge keeps the existing row layout: frame k is placed on the nerve row nearest its placed time `round(a + k*P)`, with the same forward-fill behaviour as the current merge, so postprocess step 6 (its own 1 kHz interpolation from frame anchor rows) runs unchanged. Tasks 3.1 and 3.2 are dropped and `frame_resampling.py` with them; `conduction_lag_samples` lives in `frame_placement.py` (pure) and its test in `test_frame_placement.py`.
- **D3:** the wiring lets the downstream steps run on the new folder. Verification: run frame placement and the new merge for all blocks of all neurons, writing only to the new folder. No downstream postprocess run in this plan.
- **R2 acceptance:** a block fails (listed, run raises) only if it has 0 usable edges or residual SD >= 8 ms (`max_residual_sd_ms: 8`); residual SD between 5 and 8 ms is a logged warning (`warn_residual_sd_ms: 5`). On and off residual means are reported per block. This supersedes the "n >= 3, SD < 5 ms" criterion (`min_usable_edges: 1`).
- **D4:** all blocks are evaluated, then the run raises listing every failure.
- **Shared period and normalisation:** P = 33.3457 ms; robust LED normalisation (median clean-off / clean-on levels; glitch frames listed in the sidecar) as specified in Definitions.
- **Scope:** minimal and reviewable: small pure functions, unit tests on synthetic data, no refactor of the existing merge.

## Decisions Flagged for Review

- **D1 (default exclude):** edges without a partly lit frame are excluded and counted. Prototype evidence: adding them shifted the rate; the effect on the offset alone with fixed P is untested. If wanted, a later plan adds `T_N - P/2` edges behind a config switch and compares offsets.
- **D2:** "continuous columns linearly interpolated" conflicts with step 6 (contact-point morph needs frame anchor rows and gap rules) if contact location columns are interpolated upstream. Default as decided: interpolate those listed in `continuous_columns`; Phase 4.3 must show step 6 still works, otherwise the contact-location columns move to a "held at the nearest nerve row to the frame time, NaN elsewhere" list (as in the old output) by config only.
- **D3:** the user asked for steps 5-7 on the new folder; steps 0-4 write into the same session directory and feed step 5, so Phase 4.2 likely requires the full postprocess DAG on the new folder.
- **D4:** a failed block raises at the end of the loop (after all blocks are evaluated), not on first failure, so one run lists every failure.
- **D5:** `led_on` in the new output is a frame-held label (nearest earlier frame); sub-frame LED edges live in the sidecar only.

## Timeline

| Phase | Estimated Effort | Dependencies |
|-------|-----------------|--------------|
| 1 | 0.5 day | None |
| 2 | 1 day (incl. dry run) | 1 |
| 3 | 1 day | 2 |
| 4 | 1 day (plus postprocess runtime) | 3 |

## References

- Source: `code/scripts/_4_merging/merge_neural_and_kinect_data.py`, `code/src/preprocessing/led_analysis/core/led_blinking_analyzer.py`, `code/scripts/_3_preprocessing/_8_nerve_velocity_adjustment/adjust_nerve_conduction_velocity.py`
- Related notes: `docs/development/knowledge-base/note-nerve-conduction-velocity-adjustment.md`
- Prototype measurements (local, untracked) supply P, E and the edge-class statistics quoted above.

## Modified Files

<!-- auto-generated by /plan-implement — do not edit manually -->
- code/scripts/_4_merging/__init__.py
- code/scripts/_4_merging/place_frames_on_nerve_ttl.py
- code/scripts/_4_merging/block_selection.py
- code/scripts/merging_pipeline_neuron_to_kinect_auto.py
- code/scripts/postprocess_workflow_kinect_auto.py
- code/src/primary_processing/models/kinect_config.py
- code/tests/test_postprocess_block_selection.py
- code/tests/test_postprocess_contact_interpolation_stage.py
- configs/merging_pipeline_neuron_to_kinect_auto_dag.yaml
- configs/postprocess_workflow_kinect_auto_dag.yaml
- code/src/merging/frame_placement.py
- code/tests/test_frame_placement.py
- code/tests/test_merging_pipeline_frame_placement_wiring.py
- code/tests/test_place_frames_on_nerve_ttl.py
- configs/README.md
- configs/merging_pipeline_frame_placement_dag.yaml
- docs/changelogs/camera-frame-placement-on-nerve-ttl.md
- docs/development/knowledge-base/README.md
- docs/development/knowledge-base/note-camera-frame-placement-on-nerve-ttl.md
- docs/development/plans/active/camera-frame-placement-on-nerve-ttl.md
