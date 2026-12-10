# Contact features at 1 kHz

**Date:** 2026-10-02 / 2026-10-03
**Branch:** `feature/contact-features-1khz` (from `feature/contact-interpolation`)
**Plan:** `docs/development/plans/active/contact-features-1khz.md`

## What changed

The postprocessing stage `interpolate_contacts_on_forearm` (step 6) now writes
five more columns in `blocks_contact_interpolated/<block>_merged_data_pca-xyz.csv`,
after `contact_points_is_interpolated` and `in_valid_touch`:

`contact_area_1khz`, `contact_depth_1khz`, `contact_location_x_1khz`,
`contact_location_y_1khz`, `contact_location_z_1khz`.

| row | value |
|---|---|
| Kinect-frame row inside the nerve-recorded span (anchor) | the 30 Hz cell's text, copied |
| row filled by the contact-point morph (`contact_points_is_interpolated`) | `(1 − t)·a + t·b`, `a`, `b` the bracketing anchors' 30 Hz values, `t` the morph's row fraction |
| every other row | empty (NaN) |

- Code: `postprocessing/contact_interpolation/linear_feature_interpolation.py`
  (new, pure `fill_gaps_linearly`); `interpolate_contact_points.py`
  (`gap_fractions`, `ContactMorphRun.filled_gaps`, factored out, morph output
  unchanged); `pipeline_stage.py` (source-cell checks before the morph, fill,
  mask assertion, 5 columns, report section `contact_features_1khz`); the stage
  driver refuses an up-to-date output CSV without the columns (`RuntimeError`
  naming `force_processing`, because the up-to-date check compares file times
  only). Commits 301e2cc, 0ae9337.
- `aggregate_session` is unchanged and carries the columns
  (`<session>_semicontrolled_aggregated_session.csv`).
- No DAG option, no new task, no change to the 30 Hz columns, the morph, the
  gap rule or the parquet schema (stays `contact_depth_field_interpolated` v3).
- Tests: 1017 → 1051 passed after Phase 2; 1066 passed, 7 skipped after merging
  `fix/stale-forearm-reference` (2026-10-03).

## Design history

- **Phase 0 (triangulation design, rejected).** The contact area recomputed
  from the interpolated point sets (Delaunay triangulation of the forearm,
  3-vertex rule) was ~0.39× the 30 Hz `contact_area` on anchors (median 0.387
  ST18-01, 0.388 ST13-01; gate [0.5, 2.0] failed), caused by the snapped,
  sparse contact sets. See `plans/active/contact-features-1khz/phase0-findings.md`.
- **Linear design (Basil, 2026-10-02).** Interpolate the 30 Hz values linearly
  over exactly the morph's filled rows; anchors copied; no geometry. Cubic
  interpolation was rejected for its overshoot (29 mm on locations in an
  earlier cubic interpolation, `bug-rf-explorer-nearest-vertex-distance.md`).

## Recompute (Phase 3)

All 11 sessions with blocks were recomputed (ST15-01 has none) with
`force_processing` on the stage and on `aggregate_session`, through the
driver and aggregator functions directly (the DAG YAML was not edited, no
upstream task ran). Outputs were backed up first to
`3_merged/<session>_backup_pre_1khz_20261002/` (ST18-01:
`_backup_pre_1khz_20261003/`, taken after its stale-forearm re-run). Full
table and method: `plans/active/contact-features-1khz/phase3-results.md`.

Every check passed on every block: original bytes unchanged, anchors copied as
text, filled rows exactly the flagged rows, values bitwise equal to an
independent linear recompute, no overshoot, report counts equal to the CSV,
gap counts and interpolated parquets byte-identical to the backup, aggregates
equal to the blocks.

| | 11 sessions, 99 blocks |
|---|---|
| rows | 6 798 337 |
| anchors in span (outside, empty by design) | 202 815 (1 135) |
| gaps filled | 90 282 |
| filled rows per column | 2 919 106 |
| anchors with a location value | 116 922 |

ST18-01 was recomputed on 2026-10-03 on the corrected frame-90 reference
forearm, after the merge of `fix/stale-forearm-reference` (e90ff12); its backup
was taken after that fix's own re-run.

**Location off the surface** (filled-row `contact_location_*_1khz` to the
nearest RF-centred forearm vertex): median 0.67–1.13 mm, p99 2.51–10.58 mm,
max 14.38 mm (ST14-02); no row above the 15 mm threshold. The measured 30 Hz
anchor locations themselves exceed 15 mm in ST14-02 (20.2 mm), ST18-01
(21.2 mm) and ST18-04 (23.8 mm), an upstream property.

**Run cost:** the new code adds ≈ 0.65 s to a ~100 s block (< 1 %, timed in
isolation); the 10 sessions run without a machine-load event (on 2026-10-02 from
15:41, which slowed ST16-05 about 3×) took 7 431 s against 8 688 s in their
previous runs.

## Findings for follow-up

- `aggregate_session` (`_read_block`) parses the block CSVs with pandas' default
  float parser, not `float_precision="round_trip"`, so aggregated float cells
  can differ from the block text by a few ulp (max relative 5.4e-13). This
  predates the plan and affects every float column; a separate fix is
  suggested (`note-artifact-serialization-formats.md`).

## Downstream

The output set of step 6 changed (new columns, new report keys). Consumers that
select columns by name are unaffected. Downstream consumers should read the
`*_1khz` columns instead of interpolating `contact_location_*` themselves, and
re-run whatever they derived from the aggregated session CSVs. Downstream
analyses are out of scope of this repository.

## Documentation

- `code/src/postprocessing/contact_interpolation/README.md`: outputs of the
  stage (seven columns, report keys) and the section "Contact features at 1 kHz".
- `docs/development/knowledge-base/note-spatial-alignment-pipeline.md`: C4
  corrected (the PCA-calibrated forearm is written by `calibrate_pca_xyz` from
  `forearm_deduped/`; there is no `export_forearm_pca_calibrated.py`).
- `CLAUDE.md` (git-ignored, local only; the worktree has no copy): its
  pipeline description should mention that step 6 also writes the `*_1khz`
  contact features. **Not edited here; left for the main checkout.**
