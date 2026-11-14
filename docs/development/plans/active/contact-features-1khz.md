# Plan: Contact Features at 1 kHz (Linear Interpolation of the 30 Hz Features)

**Created:** 2026-10-02 12:24
**Approved:** 2026-10-02 (Basil, design change after Phase 0; decisions delegated)
**Completed:** —
**Date:** 2026-10-02
**Author:** Basil Duvernoy
**Status:** In Progress
**Base Branch:** `feature/contact-interpolation`
**Branch:** `feature/contact-features-1khz`

---

## Overview

**What:** the postprocessing stage `interpolate_contacts_on_forearm` writes five
new columns, `contact_area_1khz`, `contact_depth_1khz`,
`contact_location_x_1khz`, `contact_location_y_1khz` and
`contact_location_z_1khz`. On every 1 kHz row that the contact-point
interpolation fills, each holds the linear interpolation of the 30 Hz feature
between the two bracketing Kinect anchors. On those anchors it holds a copy of
the 30 Hz value. Every other row is NaN.

**Why:** the stage already fills the contact point sets at 1 kHz
(`contact_points_is_interpolated`, the schema-v3 parquet), but `contact_area`,
`contact_depth` and `contact_location_*` exist on the 30 Hz anchors only, with
NaN on the ~33 rows between them. Analyses at 1 kHz need one agreed series per
feature instead of each consumer interpolating on its own (the analysis
repository's cubic interpolation of `contact_location_*` overshot by up to
29 mm, `docs/development/knowledge-base/bug-rf-explorer-nearest-vertex-distance.md`).

**How:** a pure module computes `(1 − t)·a + t·b` per filled row, with `a`, `b`
the two anchors' 30 Hz values and `t` the morph's own row fraction. The stage
feeds it the morph's gap list, so the filled rows are exactly the rows flagged
`contact_points_is_interpolated`. The new cells are appended to the stage CSV
like the two existing stage columns.

## Problem Statement

The merged CSVs are on the neural timeline (1 kHz); Kinect anchors land on
about 3.0 % of the rows (`code/src/postprocessing/contact_interpolation/README.md:137`).

- **Delivered by the contact-interpolation import:** the geodesic morph fills
  the interpolable gaps; the CSV gains `contact_points_is_interpolated` and
  `in_valid_touch`; the parquet holds every measured and filled
  `(row, vertex_id, signed_depth_mm)` (`docs/changelogs/contact-interpolation-import.md`).
- **Not delivered:** no scalar feature at 1 kHz. Between anchors the 30 Hz
  feature columns are empty (verified read-only on 2 blocks each of ST13-01 and
  ST16-05 on 2026-10-02: 0 non-empty off-anchor cells; and on the 92 210 anchors
  with contact of the 10 sessions other than ST18-01: no empty
  `contact_area`/`contact_depth`/`contact_location_x`).
- **Phase 0 showed** that recomputing the area from the interpolated point
  cloud does not reproduce the 30 Hz area (median anchor ratio ≈ 0.39, see the
  design change below), so the 1 kHz series are derived from the 30 Hz values
  themselves.

## Goals

### In Scope
1. A pure module `postprocessing/contact_interpolation/linear_feature_interpolation.py`
   that fills given gaps linearly from given anchor values and fractions.
2. Five columns appended to `blocks_contact_interpolated/<block>_merged_data_pca-xyz.csv`,
   after `contact_points_is_interpolated` and `in_valid_touch`. Every existing
   byte stays as it is.
3. A `contact_features_1khz` section in `<block>_interpolation_report.json`.
4. A stale-output guard in the stage driver.
5. The columns carried by `aggregate_session` (no code change expected; a test
   asserts it).
6. Recompute the 11 sessions and run the manual verification (Phase 3).
7. Documentation (Phase 3).

### Out of Scope
- `contact_detected_1khz` (dropped by the design change).
- Any feature recomputed from the point cloud, the forearm PLYs or a
  triangulation (rejected, see Alternatives).
- Hand-position columns (`<label>_position_x/y/z`).
- Changing the 30 Hz columns, the morph, the gap rule, `touch_scope` or the
  parquet schema (stays v3).
- A new DAG option or a separate DAG task.
- The review harness (`contact_interpolation_review_dag.yaml`) and the viewers.
- Smoothing, pressure-like derived features, or projecting the interpolated
  location back onto the forearm surface.

## Success Criteria

- [x] **Phase 0 recorded.** Gate failed (G1); Basil decided the linear design
      on 2026-10-02.
- [x] **Byte-identical prefix.** (Phase 3: 11 sessions verified, `contact-features-1khz/phase3-results.md`) For every block, each line of the stage CSV,
      with the last 5 appended fields removed, equals the same line of the
      input CSV with the 2 earlier stage columns appended, byte for byte,
      header included.
- [x] **Anchors copied.** (Phase 3: 11 sessions verified, `contact-features-1khz/phase3-results.md`) On every anchor row inside the nerve-recorded span,
      each `<name>_1khz` cell is the text of the `<name>` cell, so the parsed
      values are bitwise equal under any parser (NaN stays NaN).
- [x] **Filled rows exactly.** (Phase 3: 11 sessions verified, `contact-features-1khz/phase3-results.md`) The rows with a finite `<name>_1khz` that are
      not anchors are exactly the rows with `contact_points_is_interpolated ==
      True`, for all five columns (in-stage assertion and test).
- [x] **Linear values.** (unit tests; Phase 3: independent recompute bitwise equal on 11 sessions) On a filled row of gap `(r0, r1)` with
      `t = (r − r0)/(r1 − r0)`, `<name>_1khz == (1 − t)·<name>[r0] + t·<name>[r1]`
      exactly as the module computes it (unit tests on closed-form values).
- [x] **Every other row NaN** (Phase 3: 11 sessions verified, `contact-features-1khz/phase3-results.md`) (anchors outside the nerve span included).
- [x] **Report section** (Phase 3: 11 sessions verified, `contact-features-1khz/phase3-results.md`) with per-column counts of anchor, anchor-NaN, filled
      and NaN rows, summing to the row count.
- [x] **Stale outputs refused.** (integration test `Stale-output guard`) An up-to-date output CSV without the five
      columns raises and names `force_processing`.
- [x] **Aggregation carries the columns,** (Phase 3: 11 sessions verified, `contact-features-1khz/phase3-results.md`) equal to the block CSVs (test).
- [x] **Tests pass:** the existing suite (1017 passed, 7 skipped on
      2026-10-02) plus the new tests (1051 passed, 7 skipped after Phase 2); no change to the review option parity
      test and to the pinned review SHA-256s.
- [x] **Location check reported (Phase 3).** (Phase 3: 11 sessions verified, `contact-features-1khz/phase3-results.md`); max over filled rows 14.38 mm (ST14-02), no finding. Per session: median, p99 and max
      distance from the filled-row `contact_location_*_1khz` to the nearest
      vertex of the RF-centred forearm. A max > 15 mm is reported as a
      finding (not a gate).
- [x] **Run cost.** (new-code overhead ≈ 0.65 s per ~100 s block, < 1 %, timed in isolation; the 10 sessions run without the 2026-10-02 15:41 machine-load event took 7 431 s vs 8 688 s (−14 %); ST16-05's wall time is load-affected, see `phase3-results.md`.) Stage runtime over the 11 sessions within +5 % of the
      3.32 h baseline (the morph dominates; the fill is O(rows)).

## Definitions

- **Row:** a positional row of the block CSV (1 kHz neural timeline).
- **Anchor:** a row with a non-null `frame_index` **inside the nerve-recorded
  span** (`ContactMorphRun.rows`, after `clip_anchors_to_nerve_span`). Anchors
  outside the span are not anchors here; their `_1khz` cells are NaN, as they
  have no nerve time and the morph ignores them.
- **Filled gap:** a pair of consecutive anchors `(r0, r1)` the morph fills
  (`ContactMorphRun.filled_gaps()`), i.e. consecutive Kinect frames, both
  anchors with contact points, the same `single_touch_id > 0` under
  `touch_scope: within_touch`. Its filled rows are `r0+1 … r1−1`, `n_inner =
  r1 − r0 − 1`.
- **Row fraction:** `t_step = step/(n_inner + 1)`, `step = 1 … n_inner`, the
  fraction the morph uses (`gap_fractions`, factored out of
  `interpolate_between` so both use one definition).
- **Linear value:** `(1 − t)·a + t·b` in float64, `a`, `b` the anchors' 30 Hz
  values; the same expression and evaluation order as `blend_path_depths`.
- **Source feature columns:** `contact_area`, `contact_depth`,
  `contact_location_x`, `contact_location_y`, `contact_location_z`; the output
  name is `<name>_1khz` (the suffix names the sampling grid).
- **Anchor copy:** the `_1khz` cell of an anchor is the source cell's text,
  unchanged (`repr(float(text)) == text` held on every probed anchor; copying
  the text makes the equality hold even if it did not).

---

## Technical Design

### Design change 2026-10-02 (supersedes the triangulation design)

Phase 0 (`contact-features-1khz/phase0-findings.md`) measured, on anchors, the
area recomputed from the point cloud against the 30 Hz `contact_area`:

| Session | Median `area_1khz / contact_area` | Gate G1 [0.5, 2.0] |
|---|---|---|
| 2022-06-22_ST18-01 (single snapshot) | 0.387 (IQR 0.143–0.946) | fail |
| 2022-06-14_ST13-01 (multi snapshot) | 0.388 (IQR 0.325–0.456) | fail |

The point-cloud area is about 0.39× the 30 Hz area, insensitive to the
long-edge factor; the causes are the snapped, sparse contact sets (R1,
confirmed in ST13-01) and contacts reaching past a small reference cloud
(ST18-01). Basil decided to interpolate the 30 Hz feature values linearly
between anchors instead. Fixed decisions:

| # | Decision |
|---|----------|
| L1 | Columns `contact_area`, `contact_depth`, `contact_location_x/y/z` → `<name>_1khz`. The 30 Hz columns are untouched (append-only). |
| L2 | Anchor rows: `<name>_1khz` is a copy of the 30 Hz value (bitwise). |
| L3 | Filled rows: exactly the rows the contact-point interpolation fills, with the morph's row fraction `step/(n_inner+1)`; the gap enumeration is reused, not re-derived. |
| L4 | Every other row NaN. A NaN anchor value stays NaN; a filled row bracketed by a NaN anchor value raises. |
| L5 | No `contact_detected_1khz`. |
| L6 | No dependency on a triangulation, the forearm PLYs or the parquet point cloud. `max_edge_factor`, the rigid-correspondence check, the triangulation module and its DAG option are dropped. |
| L7 | The location chord can leave the curved forearm; a per-session distance-to-surface metric is reported in Phase 3 (finding if max > 15 mm). |
| L8 | Kept: the stale-output guard, the report section, aggregation carried by test. |

### Approach

1. **Gap list (morph).** `ContactMorphRun.filled_gaps()` returns the `(r0, r1)`
   anchor rows of the gaps the morph fills, from the same `to_fill` list its
   `segments()` loop consumes. `gap_fractions(n_inner)` is the fraction list
   `interpolate_between` uses (one definition, two callers).
2. **Source values (stage).** Before the morph, the stage reads the five
   source columns as text (`dtype=str`, `keep_default_na=False`), checks that
   every non-anchor cell is empty (the premise "30 Hz values live on anchors
   only"), and parses the anchor cells with Python's correctly rounded `float`.
   A missing source column raises `KeyError`; an input that already has a
   `_1khz` column raises `ValueError`. All of this runs before the morph, so a
   bad input fails in seconds, not after the morph.
3. **Fill (pure module).** `fill_gaps_linearly(n_rows, anchor_rows,
   anchor_values, gaps, fractions)` returns the `(n_rows, C)` values and the
   anchor and filled masks.
4. **Consistency (stage).** The filled mask must equal the
   `contact_points_is_interpolated` array the chunk loop built, or the stage
   raises.
5. **Cells (stage).** Anchor rows: the source text. Filled rows:
   `repr(float(value))`, which round-trips bitwise. Elsewhere: empty (NaN).
   They are appended after the two existing stage columns in the single
   existing `append_columns_to_csv_text` call.
6. **Report (stage).** `contact_features_1khz`: the source columns, the method
   and per-column counts `anchor`, `anchor_nan`, `filled`, `nan`
   (`anchor + filled + nan == n_rows`, `nan` including `anchor_nan`).
7. **Stale guard (driver).** When `should_process_task` reports a block up to
   date, the driver reads the output CSV header; if any `_1khz` column is
   missing it raises `RuntimeError("… set force_processing: true …")`.

**Why this approach.** The filled rows are by construction those of the
contact-point morph, so the point sets and the scalar series agree on which
rows are defined. The values at anchors are the measured ones, unchanged. It
adds no option, no file and no task, and the pure module is testable in
closed form.

### Pipeline-engineering principles applied (`~/.claude/knowledge/data-pipeline-engineering/`)

- **02 §1–2 (explicit contract; I/O apart from computation):** the module
  takes arrays and returns arrays; the CSV text, the column names and the
  report stay in the stage.
- **02 §3/§8 (validate at the boundary, fail fast):** missing or pre-existing
  columns, non-empty off-anchor cells, unparsable or infinite anchor values, a
  NaN anchor bracketing a gap, and a filled mask that differs from the morph's
  flag all raise. No fallback.
- **02 §5 (idempotency):** outputs overwritten atomically as today, plus the
  stale-output guard, because `should_process_task` compares mtimes only.
- **03 §5 (closed-form tests):** single gap, multiple gaps, anchors copied
  bitwise, NaN elsewhere.
- **03 §6 (zero vs absent):** an anchor without contact keeps its 30 Hz value
  (e.g. `contact_area = 0`, `contact_location_* = NaN`); NaN means "no value
  on this row", never 0.
- **05 §3 (DRY):** the gap list and the row fraction come from the morph code;
  the module does not re-derive the gap rule.
- **05 §6 (YAGNI):** no option for the interpolation kind; linear only.

### Knowledge-base constraints

| Note | Constraint applied |
|------|--------------------|
| `note-artifact-serialization-formats.md` | Read CSV floats with `float_precision="round_trip"` when comparing; anchors are copied as text so any parser gives equal values. A changed output set triggers a reprocessing sweep downstream: flag it before merging. |
| `note-somatosensory-units-and-calculations.md` | mm and mm² throughout; area 0 vs absent stays distinct. |
| `bug-rf-explorer-nearest-vertex-distance.md` | Motivation (no cubic interpolation of locations), and the 15 mm on-surface threshold reused by the Phase 3 location metric. |

### Alternatives Considered

| Approach | Pros | Cons | Decision |
|----------|------|------|----------|
| **Linear interpolation of the 30 Hz values over the morph's filled rows** | Reproduces the measured values on anchors exactly; no geometry dependency; cheap; closed-form testable. | Ignores the interpolated geometry; the location chord can leave the curved surface (bounded by the patch sagitta, measured in Phase 3). | **Chosen (Basil, 2026-10-02)** |
| Area from a Delaunay triangulation of the forearm, 3-vertex rule on the interpolated point sets | One definition from the 1 kHz geometry. | Phase 0: median anchor ratio to the 30 Hz area 0.387 (ST18-01) and 0.388 (ST13-01), gate [0.5, 2.0] failed; IQR 0.143–0.946 in ST18-01. The 1 kHz series would disagree with the measured anchors by a factor ~2.6. | Rejected |
| Per-vertex 1/3-area over the contact vertices | Smooth, no 3-vertex flicker. | Not the 30 Hz definition either; still depends on the snapped sparse sets that caused the Phase 0 deficit. | Rejected |
| Cubic or spline interpolation | Smooth derivatives. | Overshoots (29 mm in the analysis repository's location interpolation); can make area/depth leave the anchors' range. | Rejected |
| Fill the existing 30 Hz columns | No new columns. | Destroys the measured series and the append-only contract (Decision M). | Rejected |
| Separate DAG task after the stage | Recompute without re-running the morph. | One more CSV copy and folder; the stage already holds the gap list; `aggregate_session` rewiring. | Rejected |

### Architecture & Module Contracts

| Module / layer | Responsibility | Inputs → Outputs | Must NOT know about |
|----------------|----------------|------------------|---------------------|
| `contact_interpolation/linear_feature_interpolation.py` (new, pure numpy) | Linear fill of given gaps from given anchor values | `fill_gaps_linearly(n_rows, anchor_rows (A,), anchor_values (A, C), gaps (G, 2), fractions [G arrays]) → LinearGapFill(values (n_rows, C) float64, is_anchor (n_rows,) bool, is_filled (n_rows,) bool)` | File paths, CSV text, column names, DAG, sessions/blocks, the morph, touch ids, the gap rule, the nerve span |
| `contact_interpolation/interpolate_contact_points.py` (changed) | Exposes the gap list and the row fraction it already uses | `gap_fractions(n_inner) → list[float]`; `ContactMorphRun.filled_gaps() → (G, 2) int64` | — (morph output unchanged) |
| `contact_interpolation/pipeline_stage.py` (changed) | Reads the source cells, checks them, calls the module, checks the filled mask against the morph flag, appends the 5 columns, writes the report section | `FEATURE_SOURCE_COLUMNS`, `FEATURE_1KHZ_COLUMNS`, `feature_1khz_cells(...)` | How the gaps are chosen |
| `scripts/_5_postprocessing/interpolate_contacts_on_forearm.py` (changed) | Stale-output guard | Raises `RuntimeError` naming `force_processing` | Feature formulas |
| `configs/postprocess_workflow_kinect_auto_dag.yaml` (changed, comment only) | Step 6 comment lists the new columns | — | — |
| `scripts/_4_merging/aggregate_blocks_session.py` | Unchanged; columns flow through | — | — |

```
code/src/postprocessing/contact_interpolation/
├── linear_feature_interpolation.py  # NEW: pure linear gap fill
├── interpolate_contact_points.py    # CHANGED: gap_fractions, ContactMorphRun.filled_gaps
├── pipeline_stage.py                # CHANGED: 5 columns, checks, report section
└── __init__.py                      # CHANGED: export the new public names
```

No DAG option changes, so `test_shipped_options_match_the_review_options` and
`InterpolationParams` are unchanged.

---

## Implementation Plan

### Phase 0: Feasibility spike (triangulation design) — done, superseded
**Started:** 2026-10-02 12:30
**Completed:** 2026-10-02 12:45 (spike done; **gate FAILED on G1**, stopped for Basil; see `contact-features-1khz/phase0-findings.md`). Superseded by the design change of 2026-10-02.
**Goal:** measure whether the 3-vertex rule on snapped and morphed sets gives
sensible areas (Risk R1), and choose `max_edge_factor`.

- [x] 0.1 Scratch script (not in `code/`) reproducing the triangulation and area rule for one single-snapshot and one multi-snapshot session.
- [x] 0.2 XY edge-length histograms; `max_edge_factor` chosen (3.0); dropped triangles plotted.
- [x] 0.3 Anchor ratio `area_1khz / contact_area`.
- [x] 0.4 Gap dip.
- [x] 0.5 Anchor coverage.
- [x] 0.6 `contact-features-1khz/phase0-findings.md` written.
- [x] 0.7 Gate checked.

  **Result (2026-10-02):** G1 FAILS in both sessions (median 0.387 ST18-01
  single-snapshot, 0.388 ST13-01 multi-snapshot); G2 passes (0.821, 0.657).
  Also found: ST18-01's reference forearm was stale (upstream, being addressed on
  `fix/stale-forearm-reference`), and the anchor depth was not bitwise equal
  between CSV and parquet (1–2 ulp; irrelevant to the linear design, which
  copies the CSV cell).

**Files Modified:**
- `docs/development/plans/active/contact-features-1khz/phase0-findings.md`: findings (new)

### Phase 1: Pure linear interpolation module
**Started:** 2026-10-02 13:37
**Completed:** 2026-10-02 13:42
**Goal:** `linear_feature_interpolation.py`, unit-tested in closed form, plus
the two morph accessors it is fed from.

- [x] 1.1 `fill_gaps_linearly` with validation that raises on: `n_rows < 0`;
  anchor rows not strictly increasing or outside `[0, n_rows)`; values not
  2-D float with one row per anchor; ±inf anchor values; gaps not `(G, 2)`
  integers, not between consecutive anchors, or not strictly increasing;
  fractions count ≠ G, length ≠ `r1 − r0 − 1`, or outside (0, 1); a gap whose
  start or end value is NaN in any column.
- [x] 1.2 `LinearGapFill` frozen dataclass (`values`, `is_anchor`, `is_filled`).
- [x] 1.3 `gap_fractions(n_inner)` factored out of `interpolate_between` (same
  list, same floats), and `ContactMorphRun.filled_gaps()`.
- [x] 1.4 Export from `contact_interpolation/__init__.py`.
- [x] 1.5 Unit tests (Testing Plan).

**Files Modified:**
- `code/src/postprocessing/contact_interpolation/linear_feature_interpolation.py`: new
- `code/src/postprocessing/contact_interpolation/interpolate_contact_points.py`: `gap_fractions`, `filled_gaps`
- `code/src/postprocessing/contact_interpolation/__init__.py`: exports
- `code/tests/test_linear_feature_interpolation.py`: new
- `code/tests/test_contact_interpolation.py`: `filled_gaps` test

**Dependencies:** Phase 0 (superseded; no dependency on its numbers)

### Phase 2: Stage, driver and DAG integration
**Started:** 2026-10-02 13:43
**Completed:** 2026-10-02 13:50
**Goal:** the stage writes the five columns and the report section; stale
outputs are refused; aggregation carries the columns.

- [x] 2.1 `pipeline_stage.py`: `FEATURE_SOURCE_COLUMNS`, `FEATURE_1KHZ_COLUMNS`;
  read and check the source cells before the morph; after the chunk loop, fill
  with `run.filled_gaps()` and `gap_fractions`, assert the filled mask equals
  `is_interpolated`, build the cells, append them after the two existing
  columns, add the report section; update the module docstring.
- [x] 2.2 Driver: stale-output guard; docstring lists the new columns.
- [x] 2.3 DAG YAML step 6 comment (ruamel round-trip not needed for a comment
  edit; the file is edited as text, keys untouched) and the workflow flow
  docstring.
- [x] 2.4 Tests: `build_block` writes the five source columns (opt-out for the
  pinned review SHA-256 fixture); integration tests (Testing Plan).

**Files Modified:**
- `code/src/postprocessing/contact_interpolation/pipeline_stage.py`
- `code/scripts/_5_postprocessing/interpolate_contacts_on_forearm.py`
- `code/scripts/postprocess_workflow_kinect_auto.py` (docstring only)
- `configs/postprocess_workflow_kinect_auto_dag.yaml` (comment only)
- `code/tests/test_postprocess_contact_interpolation_stage.py`

**Dependencies:** Phase 1

### Phase 3: Recompute, verify, document (run by the orchestrator later)
**Started:** 2026-10-02 13:54
**Completed:** 2026-10-03 (except the local `CLAUDE.md` note)
**Goal:** the 11 sessions carry the columns; the checks are recorded; the docs
are current.

- [x] 3.1 (10 sessions, 2026-10-02; done by calling the driver and
  `aggregate_session_blocks` directly with `force_processing=True` and the YAML's
  options, so the YAML was never edited and no upstream task ran — decision
  P3-1 in `contact-features-1khz/phase3-results.md`.) In `configs/postprocess_workflow_kinect_auto_dag.yaml`, set
  `force_processing: true` on `interpolate_contacts_on_forearm` (required: the
  stale guard raises otherwise) and on `aggregate_session`; keep every
  upstream task at `false`. Run the postprocess workflow over the 11 sessions;
  reset both flags to `false` (ruamel round-trip). Record runtime per session
  against the existing reports (total 3.32 h).
- [x] 3.1b ST18-01: recompute and verify after `fix/stale-forearm-reference`
  is merged (done 2026-10-03 on the merge e90ff12, corrected frame-90 forearm;
  all checks pass, `phase3-results.md`).
- [x] 3.2 (11 sessions; recorded in `contact-features-1khz/phase3-results.md`,
  summarised in `docs/changelogs/contact-features-1khz.md`) Manual verification (Testing Plan), recorded in the changelog,
  including the location-to-surface metric.
- [x] 3.3 Documentation (Documentation Plan). (2026-10-03; the git-ignored
  `CLAUDE.md` item is left for the main checkout, see the Documentation Plan.)

**Files Modified:**
- `docs/changelogs/contact-features-1khz.md`: new
- `code/src/postprocessing/contact_interpolation/README.md`: section "Contact features at 1 kHz" and the outputs table
- `docs/development/knowledge-base/note-spatial-alignment-pipeline.md`: fix C4 (stale, found in planning)

**Dependencies:** Phase 2

---

## Testing Plan

All tests go under `code/tests/`, rely on the existing `conftest.py` stubs,
and run with `PYTHONPATH=code/src` from the repository root.

### Unit Tests (`test_linear_feature_interpolation.py`)
- [x] **Single gap, known endpoints:** anchors at rows 2 and 6 with values
      (10, −4) and (30, 0), fractions `gap_fractions(3)` → rows 3–5 equal
      `(1 − t)·a + t·b` exactly at t = 1/4, 1/2, 3/4.
- [x] **Anchors copied bitwise:** awkward floats (`0.1 + 0.2`, `np.nextafter`)
      on anchors come back with equal bit patterns.
- [x] **NaN outside filled rows and anchors** (lead, tail, unfilled gaps).
- [x] **Multiple gaps / touches:** three anchors pairs, two gaps listed, the
      middle unlisted gap (touch boundary) stays NaN.
- [x] **Anchor NaN not in a gap stays NaN;** anchor NaN bracketing a listed
      gap raises `ValueError`.
- [x] **Empty block** (`n_rows = 0`, no anchors) and **no gaps** (only
      anchors copied).
- [x] **Validation raises:** non-consecutive anchors in a gap, wrong fraction
      length, fraction outside (0, 1), unsorted anchors, inf value, shape
      mismatch.
- [x] **`gap_fractions`** equals `[step/(n+1)]` and is what
      `interpolate_between` uses (the morph tests and the pinned review SHAs
      stay green).

### Integration Tests (`test_postprocess_contact_interpolation_stage.py`)
- [x] **End to end:** the stage writes the five columns after
      `contact_points_is_interpolated, in_valid_touch`; non-anchor finite rows
      == flagged rows; values equal the closed-form linear values from the
      input CSV; anchors' cells are the input text.
- [x] **Byte-identical prefix:** stripping the last 5 fields reproduces the
      input line plus the two earlier stage fields.
- [x] **Touch boundary:** with two touches, the boundary gap's rows are NaN.
- [x] **Nerve span:** anchors outside the nerve span are NaN.
- [x] **Report section** with consistent counts.
- [x] **Input errors:** missing source column → `KeyError`; non-empty
      off-anchor cell → `ValueError`; a `_1khz` column already present →
      `ValueError`.
- [x] **Stale-output guard:** outputs lacking the columns, up to date →
      `RuntimeError` naming `force_processing`; `force_processing=True`
      recomputes.
- [x] **Aggregation:** `aggregate_session` carries the five columns with
      values equal to the block CSVs.
- [x] **Chunking invariance:** the existing chunk tests already compare the
      full CSV bytes, so they cover the new columns unchanged.

### Manual Verification (Phase 3)
- [x] **Location to surface:** (11 sessions, `phase3-results.md`; no filled row > 15 mm) per session, the distance from each filled
      row's `(contact_location_x/y/z_1khz)` to the nearest vertex of
      `forearm_rf_centered/<session>_forearm.ply` (`cKDTree`); report median,
      p99 and max, and the same for anchors as a baseline. Max > 15 mm →
      recorded as a finding with the rows and touches concerned (not a gate).
- [x] **Anchor copy:** (11 sessions) on the aggregated CSVs, `<name>_1khz == <name>` on
      every anchor in the nerve span (read with `float_precision="round_trip"`,
      `equal_nan`).
- [x] **Coverage:** (11 sessions) per session, rows with finite `contact_area_1khz` ==
      anchors-in-span with a value + `contact_points_is_interpolated` rows.
- [x] **One touch plotted:** (`phase3_touch_*.png`, ST13-01 blocks 01 and 02) one single-finger and one whole-hand touch,
      `_1khz` series at 1 kHz with the 30 Hz values as markers (`savefig`).

### Edge Cases
- [x] Anchor without contact (Phase 3 data: location NaN on 85 893 anchors in span, copied as empty; no filled gap next to a NaN anchor, check D): area/depth copied (0 at 30 Hz), location NaN;
      no gap is filled next to it (gap rule).
- [x] Measured duplicate points on an anchor: irrelevant (values come from the
      30 Hz cells).
- [ ] `touch_scope: any`: filled rows follow the morph, no special case.
- [x] Block with no filled gap (unit test "no gaps"): only anchors copied.

---

## Documentation Plan

- [x] `code/src/postprocessing/contact_interpolation/README.md`: section
      "Contact features at 1 kHz" (definition, anchors, NaN rules, the
      location caveat, the report keys) and the outputs table.
- [x] `docs/changelogs/contact-features-1khz.md`: the columns, Phase 0 and the
      design change, recompute statistics, the location metric, the
      reprocessing note for the analysis repository.
- [x] `docs/development/knowledge-base/note-spatial-alignment-pipeline.md`:
      correct the stale C4 section (the PCA forearm comes from
      `forearm_deduped/`, stage `calibrate_pca_xyz`).
- [ ] `CLAUDE.md` (git-ignored, local only): mention that step 6 writes the
      `*_1khz` contact features; record the edit in the changelog. (Open: the
      worktree has no copy; recorded in the changelog as left for the main
      checkout.)
- [x] Inline docstrings of the module and the stage (Phase 1–2).

---

## Rollback Plan

1. Each phase is its own commit; revert Phase 2 to return to today's stage
   (Phase 1 is inert without it).
2. Data: additive (five columns, report keys); no schema change. Consumers
   selecting by name are unaffected. Restoring byte-identical old outputs
   needs a recompute with `force_processing: true` on the reverted commit
   (~3.3 h).

---

## Risks and Mitigations

| ID | Risk | Likelihood | Impact | Mitigation |
|----|------|-----------|--------|------------|
| R1 | **Location chord off the surface.** Linear interpolation between two on-surface means can cut through the curved forearm. | Med | Low–Med | Phase 3 metric per session; > 15 mm reported as a finding; documented caveat. |
| R2 | **Linear ≠ geometry.** Area/depth between anchors are not what the interpolated point set implies. | Certain (by design) | Low | Documented; the point sets remain available in the parquet. |
| R3 | **Premise violated on other sessions** (an off-anchor 30 Hz cell, or a NaN feature on an anchor with contact). | Low (probed: 0 on 92 210 anchors, 10 sessions) | Med (the run raises) | Checked before the morph, so it fails within seconds per block. |
| R4 | **Stale outputs silently skipped** (mtime-only idempotency). | High without the guard | Med | Driver header guard raises. |
| R5 | **Re-run cost:** the columns require re-running the morph (~3.3 h). | Certain | Low | One recompute in Phase 3. |
| R6 | **Upstream redefinition** of the 30 Hz features (`pending/hand-side-contact-detection.md`). | Low | Med | Recompute; anchor-copy check shows the change. |

---

## Decisions taken during implementation (flagged for Basil)

- **I1 — Anchors = anchors inside the nerve-recorded span.** Kinect-frame rows
  outside the span (no nerve time) get NaN, consistent with the morph and the
  parquet, which ignore them.
- **I2 — Anchor copy as text.** The `_1khz` anchor cell is the 30 Hz cell's
  text, which is stronger than value equality (equal under any CSV parser).
- **I3 — Off-anchor 30 Hz cells must be empty,** otherwise the stage raises;
  a value there would make "the anchor's value" ambiguous.
- **I4 — A listed gap with a NaN endpoint raises** even if the gap had no
  inner row (cannot happen: the gap rule needs `n_inner ≥ 1`).
- **I5 — ±inf anchor values raise.**
- **I6 — Two small accessors added to the morph module** (`gap_fractions`,
  `ContactMorphRun.filled_gaps`) to reuse the gap enumeration instead of
  re-deriving it; the morph's outputs are unchanged (pinned SHA tests).
- **I7 — Column names are stage constants, not DAG options** (fixed by
  Basil's decision; no new option).

---

## Timeline

| Phase | Estimated Effort | Dependencies |
|-------|-----------------|--------------|
| Phase 0: spike (done, superseded) | — | None |
| Phase 1: pure module + unit tests | 0.5 day | — |
| Phase 2: stage/driver/DAG + integration tests | 0.5 day | Phase 1 |
| Phase 3: recompute (~3.5 h unattended), verification, docs | 0.5–1 day | Phase 2 |

---

## References

- Phase 0: `docs/development/plans/active/contact-features-1khz/phase0-findings.md`
- Related plans: `docs/development/plans/active/contact-interpolation-import.md` (Decisions L, M, U, 54); `docs/development/plans/pending/hand-side-contact-detection.md` (R6)
- Changelog: `docs/changelogs/contact-interpolation-import.md`
- Code: `code/src/postprocessing/contact_interpolation/interpolate_contact_points.py` (`interpolate_between`, `ContactMorphRun`), `pipeline_stage.py`, `interpolation_rules.py` (`classify_gaps`, `apply_touch_scope`)
