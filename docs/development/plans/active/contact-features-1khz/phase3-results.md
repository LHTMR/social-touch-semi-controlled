# Phase 3 results: contact features at 1 kHz (data runs and verification)

**Run:** 2026-10-02 13:54 – 19:31 (ST16-05 verified at 19:35), and ST18-01
on 2026-10-03 01:14 – 02:04. Worktree `social-touch-1khz-wt`, branch
`feature/contact-features-1khz`: the code of 9553af6, 301e2cc, 0ae9337 for the
first 10 sessions, and for ST18-01 the merge e90ff12 of
`fix/stale-forearm-reference` (test suite 1066 passed, 7 skipped). **No code
fix was needed.**
**Sessions:** all 11 sessions with blocks, 99 blocks. ST15-01 has no block
(`blocks_filtered/` and `blocks_rf_centered/` empty, and it is excluded from
the DAG): skipped. **ST18-01 runs on the corrected frame-90 reference
forearm.** The stale-forearm fix had already re-run it through
`aggregate_session` on 2026-10-02 (~14:30). Its backup was taken after that
re-run, so check H compares against the corrected outputs.

## How it was run

- **Entry point (decision P3-1).** `scratch/run_phase3.py` calls the stage
  driver `interpolate_contacts_on_forearm(..., force_processing=True)` and then
  `aggregate_session_blocks(..., force_processing=True)` directly. The
  interpolation options are read from the worktree's
  `configs/postprocess_workflow_kinect_auto_dag.yaml` (ruamel round-trip, read
  only, `force_processing` dropped). The DAG YAML was therefore never edited,
  and no upstream task (steps 0–5) ran. `git diff configs/` is empty. This
  replaces task 3.1's "set `force_processing: true` in the YAML and run the
  workflow" with direct calls to the same two functions with the same options.
- **Environment.** `D:/Programming/anaconda3/envs/social-touch/python.exe` with
  `PYTHONPATH=<worktree>/code/src;<worktree>/code/scripts`. The runner refuses
  to start unless `postprocessing.contact_interpolation` and the driver are
  imported from the worktree (both resolved under
  `F:\GitHub\touch_projects\social-touch-1khz-wt\code\...`).
- **Protocol.** ST13-01 block 01 alone first (forced, single block), verified.
  Then ST13-01 in full with `aggregate_session`, verified. Then one session at
  a time (backup, run, verify), stopping at the first failed check.
- **Backups.** Before any overwrite, each session's
  `blocks_contact_interpolated/` (all four files per block), aggregated CSV,
  aggregated parquet and `<session>_forearm.ply` were copied with `cp -p` to
  `3_merged/<session>_backup_pre_1khz_20261002/`. Each copy was checked by
  sha256 / `cmp` against its source. Sizes: ST13-01 532 MB, ST13-02 886 MB,
  ST13-03 1.4 GB, ST14-01 1.4 GB, ST14-02 1.6 GB, ST14-04 280 MB, ST16-02
  4.7 GB, ST16-03 745 MB, ST16-05 7.5 GB, ST18-04 1.1 GB, and ST18-01 6.1 GB in
  `2022-06-22_ST18-01_backup_pre_1khz_20261003/` (≈ 26 GB in total; 523 GB
  still free on F:). The backups are left in place. ST18-01 was verified with
  `verify_1khz.py --backup-suffix _backup_pre_1khz_20261003`.

## Checks (`scratch/verify_1khz.py`)

| | Check | Result (11 sessions, 99 blocks) |
|---|---|---|
| A | Byte prefix: each new CSV line without its last 5 fields equals the backup line, header and line terminator included. Without its last 7 fields it equals the stage input line | 0 differing lines |
| B | Anchor copy: on the anchors inside the nerve span, the `<f>_1khz` text equals the `<f>` text | 0 differing anchors |
| C | Coverage: for all 5 columns, the non-anchor rows with a `_1khz` value are exactly the `contact_points_is_interpolated` rows. Anchors outside the nerve span and all other rows are empty | exact in every block |
| D | Linear values recomputed independently (r0 and r1 are the previous and next `frame_index` rows, t = (r − r0)/(r1 − r0)). Each run of flagged rows must be a whole gap | max relative error **0.0** (bitwise equal); every run is a whole gap |
| E | No overshoot: each filled value lies in [min(a, b), max(a, b)] ± 4 ulp | 0 rows outside |
| F | Location off-surface: distance to the nearest vertex of `forearm_rf_centered/<session>_forearm.ply` | see the table; **no filled row > 15 mm** |
| G | The `contact_features_1khz` report counts per column (`anchor`, `anchor_nan`, `filled`, `nan`) equal the counts in the CSV | equal in every block |
| H | Morph unaffected: these report fields equal the backup report: `gap_counts`, `n_rows`, `n_anchor_rows`, `n_rows_interpolated`, `n_rows_in_valid_touch`, `interpolated_depth_field_rows`, `contact_mode`, `params`, `forearm_vertex_count`. The interpolated parquet and the measured sidecar have the backup's sha256 | all equal; every block parquet **byte-identical** |
| Agg | The aggregated CSV has the 5 columns and their values equal the block CSVs. Every original column equals the backup aggregate as text. The aggregated parquet has the backup's sha256. On anchors, `_1khz` equals the 30 Hz value | all pass (parsing caveat: F2) |

## Per-session results

How to read the columns:

- **Rows, counts:** rows of the block CSVs, summed over the session.
- **Filled rows:** the same number for all five columns (check C).
- **Anchor values:** the number of anchors in span with a 30 Hz value, first
  for area and depth, then for location. In brackets: anchors whose location is
  NaN (no contact on that frame); these stay NaN.
- **NaN rows:** rows left empty, NaN anchors included.
- **Stage s:** wall time of the driver call (new) against the sum of the old
  block reports (old).
- **Off-surface, in mm:** for the filled rows, and for the anchors' own 30 Hz
  locations as a baseline.

| Session | Blocks | Rows | Anchors in span (outside) | Gaps | Filled rows (each column) | Anchor values: area/depth, location (NaN) | NaN rows: area/depth, location | Stage s (new / old) | Aggregate s | Off-surface filled mm median / p99 / max | Anchor baseline mm median / p99 / max | > 15 mm | Checks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2022-06-14_ST13-01 | 4 | 354,865 | 10,623 (23) | 5,026 | 162,496 | 10,623, 6,727 (3,896) | 181,746, 185,642 | 242 / 192 | 22 | 1.13 / 3.49 / 5.91 | 1.05 / 2.99 / 5.17 | 0 | pass |
| 2022-06-14_ST13-02 | 8 | 455,764 | 13,571 (102) | 6,847 | 221,383 | 13,571, 7,362 (6,209) | 220,810, 227,019 | 397 / 279 | 34 | 0.87 / 3.25 / 6.03 | 0.85 / 3.22 / 4.27 | 0 | pass |
| 2022-06-14_ST13-03 | 10 | 642,596 | 19,164 (114) | 7,978 | 257,963 | 19,164, 9,516 (9,648) | 365,469, 375,117 | 470 / 477 | 40 | 0.68 / 3.69 / 6.33 | 0.69 / 4.36 / 7.68 | 0 | pass |
| 2022-06-15_ST14-01 | 9 | 495,297 | 14,687 (172) | 6,197 | 200,368 | 14,687, 7,769 (6,918) | 280,242, 287,160 | 514 / 688 | 39 | 0.71 / 4.33 / 6.80 | 0.72 / 5.38 / 9.15 | 0 | pass |
| 2022-06-15_ST14-02 | 6 | 495,666 | 14,791 (79) | 6,705 | 216,796 | 14,791, 10,138 (4,653) | 264,079, 268,732 | 607 / 1353 | 37 | 0.96 / 5.69 / 14.38 | 1.07 / 10.25 / 20.18 | 0 | pass |
| 2022-06-15_ST14-04 | 3 | 157,633 | 4,483 (246) | 1,665 | 53,837 | 4,483, 2,290 (2,193) | 99,313, 101,506 | 87 / 97 | 8 | 0.88 / 2.66 / 5.40 | 0.87 / 3.59 / 4.00 | 0 | pass |
| 2022-06-17_ST16-02 | 15 | 950,896 | 28,313 (214) | 13,030 | 421,299 | 28,313, 14,855 (13,458) | 501,284, 514,742 | 1940 / 2114 | 107 | 0.87 / 5.92 / 7.22 | 0.83 / 5.91 / 7.17 | 0 | pass |
| 2022-06-17_ST16-03 | 5 | 276,498 | 8,252 (43) | 3,923 | 126,844 | 8,252, 4,097 (4,155) | 141,402, 145,557 | 225 / 238 | 19 | 0.67 / 3.70 / 4.62 | 0.66 / 3.69 / 4.61 | 0 | pass |
| 2022-06-17_ST16-05 | 16 | 1,296,462 | 38,877 (16) | 17,082 | 552,321 | 38,877, 23,724 (15,153) | 705,264, 720,417 | 14146 / 4626 † | 171 | 0.98 / 6.62 / 9.18 | 1.07 / 7.63 / 10.94 | 0 | pass |
| 2022-06-22_ST18-01 ‡ | 16 | 1,267,962 | 37,981 (58) | 17,116 | 553,406 | 37,981, 24,989 (12,992) | 676,575, 689,567 | 2632 / 2898 | 165 | 0.99 / 10.58 / 13.88 | 1.16 / 11.09 / 21.21 | 0 | pass |
| 2022-06-22_ST18-04 | 7 | 404,698 | 12,073 (68) | 4,713 | 152,393 | 12,073, 5,455 (6,618) | 240,232, 246,850 | 317 / 352 | 26 | 0.75 / 2.51 / 3.56 | 0.75 / 2.77 / 23.79 | 0 | pass |

† **The ST16-05 runtime cannot be compared with the old run.** A CPU-heavy
foreground process (`bf6`) started at 15:41 and kept the CPU at 100 % for the
rest of the run. ST16-05 ran from 15:35 to 19:31, and its large multi-contact
blocks were 4.1–6.1× slower than before (block 04: 4412 s vs 1085 s; block 08:
4495 s vs 744 s). It is the only session that ran after 15:41; ST18-04
finished at 15:31. All sessions also shared the machine with the ST18-01
re-run in the main checkout.

‡ **ST18-01 runs on the corrected frame-90 reference forearm.** The "old"
runtime is the post-fix run of 2026-10-02. The CPU load had ended by then
(no `bf6` process).

**Totals (11 sessions):** 6,798,337 rows; 202,815 anchors in span (1,135
outside the span, empty by design); 90,282 gaps; **2,919,106 filled rows** per
column; 116,922 anchors with a location value.

**Run cost.** Success criterion: within +5 % of the baseline.

- The 10 sessions run without the 15:41 load (the 9 that finished before it,
  plus ST18-01) took 7,431 s, against 8,688 s for the same sessions in the old
  runs (−14 %). The old runs had their own load noise.
- The new code alone, timed on ST13-01 block 02 (104,866 rows): feature read
  0.25 s + fill 0.05 s + cells 0.34 s ≈ 0.65 s, against a block of about
  100 s. That is under 1 %.

The criterion is met on the isolated overhead. The ST16-05 wall time comes
from the machine load, not from the code.

## Findings

- **F1: no interpolated location is more than 15 mm off the surface.**
  - Filled rows: max 14.38 mm (ST14-02) and 13.88 mm (ST18-01); every other
    session ≤ 9.18 mm. Medians are 0.67–1.13 mm and p99 2.51–10.58 mm, close
    to the anchors' own 30 Hz locations.
  - The measured 30 Hz anchor locations exceed 15 mm in three sessions
    (20.18 mm in ST14-02, 21.21 mm in ST18-01, 23.79 mm in ST18-04). That comes
    from the measured location upstream, not from the interpolation: in all
    three the filled rows stay below the anchors' own maximum.
  - Recorded only; no action.
- **F2: `aggregate_session` parses floats with pandas' default parser.** This
  predates this plan.
  - `_read_block` calls `pd.read_csv(path)` without
    `float_precision="round_trip"`, then writes `repr`. As a result, part of
    the float cells in an aggregated CSV differ from the block CSV text by a
    few ulp. For example, 173,784 of the 853,889 non-empty `_1khz` cells in
    ST13-01 differ (≈ 20 %); the max relative difference over all sessions is
    5.4e-13 (ST14-02).
  - The backup aggregates show the same in the 30 Hz `contact_location_*`
    columns, which is how we know it predates this plan.
  - The aggregated `_1khz` values equal the block values exactly when the
    blocks are parsed the way the aggregator parses them. The anchor copy also
    holds on the aggregate, because both columns go through the same parser.
  - Not fixed here: the plan keeps the aggregator unchanged, and a fix would
    change the 30 Hz columns of every aggregate. **Flagged for a separate
    fix:** `float_precision="round_trip"` in `_read_block`, as
    `note-artifact-serialization-formats.md` requires.
- **F3: background time limit on ST16-05.**
  - The first ST16-05 shell wrapper was stopped at its 2 h limit during
    block 08.
  - The Python process kept running and finished the stage and the aggregate
    at 19:31. Verification ran afterwards.
  - No partial output remained: every block has its report, and verification
    passed on all 16 blocks.

## Plots (manual verification: "one touch plotted")

- `phase3_touch_2022-06-14_ST13-01_b01.png`: a single-finger touch (block 01,
  `contact_mode: single`, touch 11, 1,002 filled rows).
- `phase3_touch_2022-06-14_ST13-01_b02_multi.png`: a whole-hand touch
  (block 02, `contact_mode: multi`, touch 10, 1,326 filled rows).

In both plots, the `_1khz` series passes through every 30 Hz anchor and runs
straight between anchors. It is NaN outside the touch. The 0-area anchors
outside the touch keep their copied value.

## Files

- `scratch/run_phase3.py`: the runner.
- `scratch/verify_1khz.py`: checks A–H and the aggregate check.
- `scratch/results_table.py`: builds the table above.
- `scratch/plot_touch_1khz.py`: draws the plots.
- `scratch/verify_<session>.json`: per-session results, including the worst
  off-surface rows and touches when there are any.
- `scratch/runtimes.json`: wall times of the driver and aggregate calls.

## ST18-01

Done on 2026-10-03, after the merge of `fix/stale-forearm-reference` (e90ff12):

1. Backup to `2022-06-22_ST18-01_backup_pre_1khz_20261003/` (6.1 GB, sha256
   checked).
2. `run_phase3.py --session 2022-06-22_ST18-01 --aggregate`: stage 2632 s,
   aggregate 165 s.
3. `verify_1khz.py --session 2022-06-22_ST18-01 --aggregate --backup-suffix
   _backup_pre_1khz_20261003`: all checks pass. Every parquet (16 blocks plus
   the session parquet) is byte-identical to the post-fix backup.
