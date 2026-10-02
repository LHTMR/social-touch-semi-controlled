# Plan: Contact Features at 1 kHz from the Interpolated Contact Point Cloud

**Created:** 2026-10-02 12:24
**Approved:** —
**Completed:** —
**Date:** 2026-10-02
**Author:** Basil Duvernoy
**Status:** In Progress
**Base Branch:** `feature/contact-interpolation`
**Branch:** `feature/contact-features-1khz`

---

## Overview

**What:** the postprocessing stage `interpolate_contacts_on_forearm` gets a pure
feature function that computes, on every 1 kHz row that has a contact point set
in the interpolated depth field, a contact area, a contact depth, a contact
location (x, y, z) and a contact flag. They are written as six new columns
(`*_1khz`) of the stage CSV.

**Why:** the stage already fills the contact point sets at 1 kHz
(`<block>_contact_depth_field_interpolated_pca-xyz.parquet`, schema v3).
`contact_area`, `contact_depth` and `contact_location_x/y/z` are still on the
30 Hz anchors only, with NaN on the ~33 rows between them. The point sets and
the scalar features therefore disagree on rate and on what they describe.

**How:**
- One Delaunay triangulation of the session forearm per session. It is computed
  in the frame where XY is provably single-valued (the dedup frame, see check a)
  and carried to the RF-centred PLY by vertex index.
- A vectorised per-row "all three vertices in contact" triangle test, done as a
  sparse matrix product.
- Per-row max |depth| and mean location.
- All of it runs on the parquet chunks the stage already builds.

## Problem Statement

The merged CSVs are on the neural timeline (1 kHz), and Kinect anchors land on
about 3.0 % of the rows (`code/src/postprocessing/contact_interpolation/README.md:137`).

- **What the contact-interpolation import delivered.** It fills the
  interpolable gaps with the geodesic morph:
  - the CSV gains `contact_points_is_interpolated` and `in_valid_touch`;
  - the parquet holds every measured and filled `(row, vertex_id,
    signed_depth_mm)`, 1.05 × 10⁹ entries over 11 sessions
    (`docs/changelogs/contact-interpolation-import.md`, totals table).
- **What it did not deliver.** No scalar feature was derived from those sets.
  Between anchors, `contact_area`, `contact_depth` and `contact_location_*`
  remain NaN. `contact_detected` is sample-and-hold, forward-filled by the merge
  (`code/scripts/_4_merging/merge_neural_and_kinect_data.py:160`).
- **Consequence downstream.** Any analysis that relates spike timing to touch
  features at 1 kHz has two choices, and neither is good:
  - interpolate the 30 Hz scalars itself. The analysis repository's cubic
    interpolation of `contact_location_*` overshot by up to 29 mm
    (`docs/development/knowledge-base/bug-rf-explorer-nearest-vertex-distance.md`);
  - recompute features from the parquet, with no agreed definition.

  The interpolated geometry exists but its summary features do not, so each
  consumer would invent its own and they would disagree.

## Goals

### In Scope
1. A pure module `postprocessing/contact_interpolation/contact_features.py`
   containing:
   - a session-level forearm triangulation, with a long-edge filter and the
     fail-loud validity checks;
   - the per-row feature computation.
2. Six new columns appended to the stage CSV
   `blocks_contact_interpolated/<block>_merged_data_pca-xyz.csv`:
   `contact_area_1khz`, `contact_depth_1khz`, `contact_location_x_1khz`,
   `contact_location_y_1khz`, `contact_location_z_1khz` and
   `contact_detected_1khz`. Every existing byte stays as it is.
3. One required DAG option, `contact_features.max_edge_factor`, validated with
   no code default (`interpolation_params.py` style).
4. The driver also reads `forearm_deduped/<session>_forearm.ply` and its dedup
   metadata, to triangulate in the dedup frame and prove that it corresponds to
   the RF-centred PLY.
5. A feature section in `<block>_interpolation_report.json`.
6. The new columns carried through `aggregate_session` into
   `<session>_semicontrolled_aggregated_session.csv`. No code change is
   expected there; a test asserts it.
7. Recompute the 11 sessions and run the manual verification below.
8. Documentation, including the correction of `CLAUDE.md:47` (see Documentation
   Plan) and of the stale C4 section of `note-spatial-alignment-pipeline.md`.

### Out of Scope
- Hand-position columns (`<label>_position_x/y/z`), by user decision 4.
- Changing the 30 Hz columns or how they are computed, in pre- or
  postprocessing.
- Changing the morph, the gap rule, `touch_scope` or the parquet schema (stays
  v3; no column added).
- Pressure-like derived features (depth/area) and any smoothing or filtering of
  the new series.
- Adding these columns to the review harness (`contact_interpolation_review_dag.yaml`)
  or to the viewers.
- Hand-side contact detection (`pending/hand-side-contact-detection.md`). See
  Risks: if that plan lands, these columns must be recomputed.
- A separate DAG task for features (Alternatives, rejected).

## Success Criteria

- [ ] **Phase 0 gate passed.** Every session meets the thresholds in Phase 0,
      or Basil has decided how to proceed. The thresholds themselves are an
      open question for Basil.
- [ ] **Byte-identical prefix.** For every block, each line of the stage CSV,
      with the last 6 appended fields removed, equals the same line of the
      input CSV after the 2 stage columns are appended. This is checked byte
      for byte, header included.
- [ ] **New columns defined exactly where sets exist.**
  - On every row that has ≥ 1 parquet entry, all six new columns are finite.
  - On every row with no parquet entry, all six are NaN (empty cell).
  - Checked in-stage (raises) and by test.
- [ ] **Every interpolated row has features.** Every row with
      `contact_points_is_interpolated == True` has finite
      `contact_area_1khz`. In-stage assertion.
- [ ] **Depth matches on anchors.** On every anchor row that has parquet
      entries, `contact_depth_1khz == contact_depth` bitwise, after reading the
      CSV with `float_precision="round_trip"`. This follows from
      `deduplicate_xy_points.py:16-19`.
- [ ] **Location matches on anchors.** On every such anchor row,
      `|contact_location_k_1khz − contact_location_k| ≤ 1e-3 mm` for
      k ∈ {x, y, z}. The bound covers float32 coordinates in the parquet.
- [ ] **Vertex correspondence checked.** The triangulation-frame check runs
      for every session. Recorded per block in the report:
      - Kabsch residual ≤ 0.2 mm;
      - min XY separation > `dedup_epsilon`;
      - number of triangles dropped by the long-edge filter.
- [ ] **Aggregation carries the columns.** `aggregate_session` output contains
      the six columns, with values equal to the block CSVs.
- [ ] **Run cost bounded.** The stage runtime over the 11 sessions grows by
      ≤ 25 % (baseline 3.32 h), and peak RSS by ≤ 1 GB (baseline 3.47 GB).
- [ ] **Tests pass.** All existing tests pass, with the one documented change
      to `test_shipped_options_match_the_review_options`, and so do the new
      tests.

## Definitions

- **Row:** a positional row of the block CSV, the 1 kHz neural timeline. This
  is the parquet `row` column.
- **Contact point set of a row:** the parquet entries of that row, measured and
  filled. Vertex set = the distinct `vertex_id`s. Entry multiset = all entries,
  duplicates included. Measured entries may repeat a `vertex_id`, because two
  CSV points can snap to one vertex (`project_contacts_onto_forearm.py:154-157`);
  filled entries are distinct per `(row, vertex_id)`.
- **Row with a contact point set:** a row with ≥ 1 parquet entry. Concretely,
  either:
  - an anchor (Kinect-frame) row inside the nerve-recorded span whose
    `contact_points` cell is non-empty, or
  - a row flagged `contact_points_is_interpolated`.

  Every other row has none: touch boundaries, frame skips, onset/offset,
  no-contact gaps, rows outside valid touches that were not anchors, rows
  outside the nerve span, and anchors with empty contact.
- **Dedup frame:** the coordinates of `forearm_deduped/<session>_forearm.ply`.
  This is the ICP-registered frame in which `deduplicate_xy` ran DBSCAN on XY
  (`deduplicate_xy_points.py:130`).
- **RF-centred frame:** the coordinates of `forearm_rf_centered/<session>_forearm.ply`.
  This is where the parquet's `x, y, z` live and what `vertex_id` indexes.
  `coordinate_space` is `rf_centered`, or `pca_calibrated` on pass-through.
- **Rigid correspondence:** the two PLYs have the same vertex count `N`.
  The Kabsch fit (rotation + translation, no scale) of dedup-frame vertex i
  onto RF-centred vertex i, for all i, has max residual ≤ `RIGID_TOL_MM` = 0.2 mm.
  That tolerance is the worst case of two 0.1 mm roundings:
  `set_xyz_reference_from_gestures.py:643` and `center_on_receptive_field.py:238`.
  Each rounding contributes ≤ 0.05 mm per axis, so the bound is ≤ 0.1 mm per
  axis and ≤ 0.174 mm in 3D.
- **XY single-valued (triangulation-frame validity):** in the dedup frame,
  every pair of distinct vertices is more than `dedup_epsilon` apart in XY.
  This holds by construction: DBSCAN with `min_samples=1` makes clusters the
  connected components of the ε-graph. It is asserted, not assumed.
- **Complete triangle of a row:** a kept triangle whose three vertex ids are
  all in the row's vertex set. This is the rule of `contact_depth_field.py:254`,
  with "in contact" meaning "in the set".
- **Long-edge triangle:** a Delaunay triangle with any edge, measured in
  dedup-frame XY, longer than `max_edge_factor × median_edge_xy`.
  `median_edge_xy` is the median XY length over the unique edges of the raw
  triangulation.
- **`_1khz` column:** defined row by row on the 1 kHz timeline from the
  row's own point set. The suffix names the sampling grid, not interpolation:
  anchors are included.

---

## Technical Design

### User decisions (fixed; recorded, not re-opened)

| # | Decision | How this plan applies it |
|---|----------|--------------------------|
| U1 | `contact_area` comes from a 2D Delaunay triangulation in XY of the session forearm cloud, built once per session. A triangle counts when all 3 vertices are in the row's set. Area = sum of 3D triangle areas in mm². | Triangulation connectivity is built once per session. The 3D areas use RF-centred coordinates. **See Deviation D1 (the XY frame used for connectivity).** |
| U2 | One definition on every row with a set, anchors included: area; depth = max \|signed_depth_mm\|; location = unweighted mean of the row's points; detected. The 30 Hz columns are left untouched. | `compute_row_features` makes no distinction between `is_measured` entries and others. |
| U3 | Rows with no point set are NaN in the new columns. | NaN in all six, `contact_detected_1khz` included. **See Open Question Q1.** |
| U4 | Hand-position columns are out of scope. | Not touched. |

### Approach

**1. Triangulation, once per session (driver).**
- **Load the inputs.**
  - Load both PLYs with `surface_morph.load_forearm_vertices`, which uses
    `plyfile` and keeps file order.
  - Read `ForearmDedupMetadata` beside the dedup PLY.
  - Cross-check the vertex counts against each other and against
    `n_vertices_deduped`.
  - Cross-check that the parquet metadata's `dedup_epsilon` equals the
    sidecar's.
- **Prove rigid correspondence.** Run the Kabsch fit and require residual
  ≤ 0.2 mm. A failure raises with the residual and the worst vertex.
- **Triangulate in dedup-frame XY.**
  - Check XY single-valuedness: min nearest-neighbour XY distance
    > `dedup_epsilon`, using a `cKDTree` with k = 2.
  - Run `scipy.spatial.Delaunay`. Every input point must be a vertex of some
    simplex (`tri.coplanar` empty); otherwise raise.
- **Filter.** Drop long-edge triangles (U1-b). Raise if every triangle is
  dropped.
- **Precompute.**
  - The 3D area of each kept triangle, `0.5‖(v1−v0)×(v2−v0)‖`, in RF-centred
    coordinates. This is the formula of `contact_depth_field.py:262-268`, and
    winding does not matter because the area is unsigned.
  - A sparse vertex→triangle incidence matrix `A` (N × T, CSR, 3 non-zeros per
    column).

**2. Per-row features, per chunk (stage).**

The stage already builds the v3 table chunk by chunk, each chunk holding whole
rows sorted by row (`pipeline_stage.py:507-532`). On each chunk table:

- **Area.**
  - Take the unique `(row, vertex_id)` pairs. This removes measured duplicates,
    so a duplicate cannot complete a triangle twice.
  - Build the sparse indicator `M` (rows_in_chunk × N) and compute `C = M @ A`.
  - Complete triangles are the entries with `C.data == 3`.
  - `area[row] = Σ tri_area[t]` over the complete triangles, computed with
    `np.bincount(..., weights=...)`.
  - A row with a set but no complete triangle (1–2 vertices, or a sparse set)
    gets **0.0**, not NaN: the set exists and its area is zero (guide 03 §6,
    zero vs absent).
- **Depth:** `max |signed_depth_mm|` over the row's entries, with
  `np.maximum.reduceat` on the row boundaries.
- **Location:** the mean of the parquet `x, y, z` over the row's entry multiset
  (duplicates kept), using float64 sums of the float32 coordinates. On anchors
  this reproduces the postprocessing definition
  (`project_contacts_onto_forearm.py:223`, the mean of the projected points,
  duplicates included). On filled rows the entries are distinct. **See Open
  Question Q3.**
- **Detected:** 1.0.
- **Write-back.** The results are scattered into per-row float64 arrays that
  start as NaN. A row written by two chunks raises, mirroring the existing
  `is_interpolated` guard at `pipeline_stage.py:527-528`.

**3. Write (stage).**
- `append_columns_to_csv_text` gets the six new columns after the two existing
  ones.
- A new `float_cells` helper writes `repr(float)` for finite values and the
  empty string for NaN. That is what `DataFrame.to_csv` writes, and it
  round-trips bitwise.
- The report gains a `contact_features` section:
  - params, triangulation PLY path, `N`, raw and kept triangle counts,
    `median_edge_xy_mm`, threshold, Kabsch residual, min XY separation;
  - counts of rows with features, rows with area 0, and rows with < 3 distinct
    vertices.

**Why this approach.** It keeps the user's definitions (U1–U3). It adds no new
file, folder or task. It reuses the chunk stream, so the memory bound
(Decision U) holds. It computes all rows through one code path, so anchors and
filled rows cannot drift apart.

### Pipeline-engineering principles applied (`~/.claude/knowledge/data-pipeline-engineering/`)

- **01 (batch pipe-and-filter):** a pure filter function inside an existing
  filter. No orchestrator and no new stage.
- **02 §1–2 (explicit contract; I/O separate from computation):**
  `contact_features.py` takes arrays and returns arrays or dataclasses. PLY,
  JSON and parquet I/O stays in the driver and stage.
- **02 §3 (validate at the boundary):**
  - vertex counts, epsilon and units (`units == "mm"`, already enforced by
    `interpolated_depth_field_io.py:166`);
  - the rigid correspondence and XY single-valuedness checks;
  - option types.

  All of these raise and none fall back.
- **02 §4/§7 (purity; config as arguments):** no module state, and
  `max_edge_factor` is passed in.
- **02 §5 (idempotency):**
  - outputs are overwritten atomically, as today;
  - a stale-output guard is added, because `should_process_task` compares
    mtimes only (see Phase 2).
- **02 §11 / 03 §1 (provenance):** the parameters, the triangulation PLY and
  the validity diagnostics go into the report JSON.
- **03 §5 (closed-form tests):** flat grids, a single triangle, a missing
  vertex, rigid-transform invariance.
- **03 §6 (zero vs absent):** area 0.0 means a set with no complete triangle;
  NaN means no set.
- **05 §3 (DRY):** the triangle rule and the area formula are those of
  `contact_depth_field.py`. They are restated in the docstring with a pointer;
  they are not imported, because that package root pulls in Open3D and PyQt5.
- **05 §6 (YAGNI):** no pluggable meshing strategy, and no alpha-shape.

### Knowledge-base constraints

| Note | Constraint applied |
|------|--------------------|
| `note-spatial-alignment-pipeline.md` | The chain is ICP (rigid) → dedup XY (filter, ICP frame) → snap → PCA (rotation) → RF centring (translation). Its C4 section is **stale**: the code builds the PCA forearm from the deduped PLY (`postprocess_workflow_kinect_auto.py:576`), not from `_unified_registered.ply`, and `export_forearm_pca_calibrated.py` no longer exists. This plan relies on the code and fixes the note (Documentation Plan). |
| `note-somatosensory-units-and-calculations.md` | mm and mm² throughout. Area is the sum of the 3D areas of triangles with all 3 vertices in contact. Depth is max \|d\|. Area 0 vs absent must stay distinct for any depth/area consumer. |
| `note-artifact-serialization-formats.md` | `signed_depth_mm` is float64, which is why the anchor depth test is bitwise. Read the CSV with `float_precision="round_trip"`. A changed output set triggers a reprocessing sweep: flag it before merging. |
| `bug-rf-explorer-nearest-vertex-distance.md` | It motivates this feature: no 1 kHz cubic interpolation of scalars. The location here is a mean of on-surface vertices, so it can leave the surface only on a curved patch, by at most the patch sagitta. |
| `bug-contact-detection-winding-inversion.md` | Area is unsigned, so winding is irrelevant. A row whose set covers every forearm vertex is the signature of a corrupted frame. Count such rows in the report; do not silently accept them. |
| `note-forearm-icp-registration.md` | ICP parameters are written as if in metres. Do not copy any of them; every tolerance here is in mm. |
| `investigation-slim-uv-delaunay-quality.md`, `report-preprocessing-forearm-mesh-construction.md` | XY Delaunay spans the convex hull, so long triangles bridge concavities and holes. Measure edge length in 2D XY, not 3D, because curvature inflates 3D length. A 2.5D Delaunay is manifold, so no clean-up pass. Triangulate once and cache. |

### Answers to the geometric checks

- **(a) Triangulation frame.**
  - XY dedup runs in the ICP-registered frame. `deduplicate_xy_flow` gets
    `source_forearm` and `registered_files`
    (`postprocess_workflow_kinect_auto.py:544-552`), and DBSCAN runs on
    `points[:, :2]` (`deduplicate_xy_points.py:130`).
  - PCA calibration is `(p − m1)·R1ᵀ`, then an XY shift and `R2`
    (`calibration_pca_engine.py:80-107`).
    - `R1` maps tapping PC1 to Z. It is a general 3D proper rotation
      (`:47-53`) and **changes XY**.
    - `R2` rotates about Z only (`:69-75`), which keeps single-valuedness.
  - RF centring is a pure translation (`center_on_receptive_field.py:196-202`,
    `:237`).
  - So the RF-centred cloud is **not guaranteed single-valued in XY**.
  - Vertex identity holds:
    - PCA and RF centring rewrite the PLY in file order, with no reorder and no
      count change (`set_xyz_reference_from_gestures.py:640-646`;
      `center_on_receptive_field.py:236-240`; documented at
      `project_contacts_onto_forearm.py:13-20`);
    - `vertex_id` comes from projection onto the deduped PLY
      (`project_contacts_onto_forearm.py:203-207`);
    - the stage indexes the RF-centred PLY in file order
      (`surface_morph.py:214-230`, `pipeline_stage.py:269`).
  - **Fix:** triangulate in dedup-frame XY. Map by index, which is the
    identity. Compute areas in RF-centred 3D. Assert rigid correspondence and
    XY separation.
- **(b) Long-edge filter.** Yes: drop triangles with any XY edge longer than
  `max_edge_factor × median_edge_xy`.
  - `max_edge_factor` is a required option, a float > 1, with no code default.
  - The value is chosen in Phase 0 from per-session XY edge-length histograms.
    Interior edges cluster near the spacing s and √2·s; pick the factor in the
    gap before the hull tail, and confirm it on plots of the dropped triangles.
    The candidate to evaluate first is 3.0.
  - Why the filter is needed: a long triangle counts only if all 3 vertices are
    in contact. That happens when a whole-hand contact spans a concavity or a
    hole in the cloud. Without the filter, the hole's area would be counted.
- **(c) One PLY per session.**
  - Postprocessing uses one forearm PLY per session:
    `fetch_forearm_of_reference` resolves `<session>_unified_registered.ply`
    (`fetch_forearm_of_reference.py:21-52`), and every block is moved into
    that frame by its per-snapshot 4×4 (`apply_icp_registration.py:228-230`,
    `:277-278`).
  - Preprocessing's multiple representative-frame references are merged
    upstream (`register_session_forearms.py:38-46`).
  - **Contract:** one triangulation per session. Each block's parquet
    `reference_ply_vertex_count` must equal `N`; this is already checked by
    `check_reference_vertex_count`, `interpolation_rules.py:486-507`, and
    remains enforced.
  - **Consequence (Risk R1):** multi-snapshot sessions have an interleaved,
    merged cloud, so snapped contact sets may be sparse relative to the
    triangulation.
- **(d) CSV, parquet and aggregation.**
  - **CSV:** `append_columns_to_csv_text` reads the whole input as text and
    appends ready-made cells. It does not stream (`pipeline_stage.py:128-174`),
    and it is called once at the end (`:551-554`).
  - **Parquet:** streamed per chunk by `BlockDepthFieldWriter` (`:507-532`,
    `:556`).
  - **Aggregation:** `write_aggregated_csv` builds the column union from dtype
    proxies and reindexes each block onto it
    (`aggregate_blocks_session.py:76-99`), so new columns flow through. Note
    that `postprocess_workflow_kinect_auto.py:597-625` is only the stage
    wiring.
  - **Versions:** none to bump.
    - Parquet: unchanged, `BLOCK_SCHEMA_VERSION = "3"`
      (`interpolated_depth_field_io.py:77`).
    - CSVs: unversioned.
    - The report gains keys.
- **(e) Anchors.**
  - The merge puts Kinect row k at row `int(k × nerve_Fs/kinect_Fs)`
    (`merge_neural_and_kinect_data.py:142-148`) and forward-fills only
    `led_on` and `contact_detected` (`:151-160`).
  - The stage finds anchors as rows with a non-null `frame_index`
    (`pipeline_stage.py:473`).
  - Anchors inside the nerve span carry their measured sidecar rows in the
    parquet, verbatim, with `is_measured=True` (`:197-224`, `:271-279`,
    `:493-495`). So anchors get their features from the same code path as
    filled rows.
  - Anchors outside the nerve span have no entries, so their new columns are
    NaN.
- **(f) Units.**
  - The parquet metadata `units` must be `"mm"` (`interpolated_depth_field_io.py:93`,
    `:166`).
  - Dedup epsilon is in mm (`deduplicate_xy_points.py:115-118`).
  - The RF offset is in mm (`center_on_receptive_field.py:234`).
  - The KB somatosensory note §1 states mm throughout.
  - Therefore x/y/z are in mm and areas in mm².

### Alternatives Considered

| Approach | Pros | Cons | Decision |
|----------|------|------|----------|
| **A. Features inside `interpolate_contacts_on_forearm`, from the chunk tables** | One code path for anchors and filled rows. No extra CSV copy or folder. Within the Decision U memory bound. Matches the user's framing ("add to the stage"). | Changing `max_edge_factor` means `force_processing`, which re-runs the morph (~3.3 h for all sessions). | **Chosen** |
| B. New DAG task `compute_contact_features_1khz` after the stage | Feature parameters can change without re-morphing. Independent idempotency. | One more full CSV copy per block and one more folder. `aggregate_session` would be rewired. Outside the user's framing. | Rejected. Revisit if `max_edge_factor` turns out to need iteration after Phase 0. |
| Per-vertex 1/3-area (sum of incident-triangle area/3 over the contact vertices) | Smooth; no 3-vertex flicker. | Counts partial triangles at the patch rim, so it is not the 30 Hz definition. Rejected by the user. | Rejected |
| Linear blend of the two anchors' `contact_area` along the gap | Trivial and cheap. | Ignores the interpolated geometry, and gives a different definition on filled rows than on anchors. Rejected by the user. | Rejected |
| Fill the existing `contact_area` / `contact_depth` / `contact_location_*` columns | No new columns. | Destroys the measured 30 Hz values and breaks the byte-identical-input contract (Decision M). Rejected by the user. | Rejected |
| Triangulate the RF-centred PLY directly in its XY | One PLY input. | XY single-valuedness is not guaranteed after `R1` (check a). Its validity would be luck. | Rejected, replaced by D1 |
| Triangulate in a frame recovered by inverting the PCA rotation from `pca-xyz_transformation-matrices.json` | No dedup-PLY input. | Re-implements a transform inverse and depends on JSON key names. The dedup PLY is the very cloud the separation guarantee is about. | Rejected |
| Alpha shape or circumradius filter in place of the edge factor | Principled hull trimming. | One more concept and parameter, with no evidence that it is needed (YAGNI). The existing GUI helper already uses an edge cap (`forearm_stage_inspector.py:146-175`). | Rejected |
| Per-row boolean mask over all T triangles | Simplest code. | O(rows × T): about 6.8 M rows × ~3.5 × 10⁴ triangles, infeasible. | Rejected, replaced by the sparse product |

### Architecture & Module Contracts

| Module / layer | Responsibility | Inputs → Outputs | Must NOT know about |
|----------------|----------------|------------------|---------------------|
| `contact_interpolation/contact_features.py` (new, pure numpy/scipy) | Triangulation, its validity checks, and per-row features | `check_rigid_correspondence(src (N,3), dst (N,3), tol_mm) → residual_mm`; `triangulate_forearm_xy(xy_frame_vertices (N,3), area_frame_vertices (N,3), *, min_xy_separation_mm, max_edge_factor) → ForearmTriangulation`; `compute_row_features(rows, vertex_ids, signed_depth_mm, xyz, triangulation) → RowFeatures` | File paths, PLY/parquet/JSON formats, DAG, sessions/blocks, CSV column names, 30 Hz vs 1 kHz, anchors vs filled (`is_measured`), touch ids, the dedup algorithm |
| `ForearmTriangulation` (frozen dataclass, same module) | Holds the session triangulation | `triangles (T,3) int64`, `triangle_area_mm2 (T,) float64`, `incidence` (CSR, N×T), `n_vertices`, `diagnostics` (raw/kept counts, `median_edge_xy_mm`, `max_edge_xy_mm`, `min_xy_separation_mm`) | Where its vertices came from |
| `RowFeatures` (frozen dataclass, same module) | Features of the rows in one call | `rows (R,) int64` sorted unique; `area_mm2`, `depth_mm`, `x`, `y`, `z` `(R,) float64`; `n_distinct_vertices (R,) int64` | Column names |
| `contact_interpolation/contact_feature_params.py` (new) | Validates the `contact_features` options mapping | `ContactFeatureParams.from_options(options, where) → ContactFeatureParams(max_edge_factor: float)`. Exactly these keys, no defaults, `max_edge_factor > 1`, bool rejected. | Files, sessions, DAG handler, algorithm |
| `contact_interpolation/pipeline_stage.py` (changed) | Calls `compute_row_features` per chunk, scatters into per-row arrays, asserts coverage, appends 6 columns, writes the report section | `interpolate_block_on_forearm(..., triangulation: ForearmTriangulation, feature_params: ContactFeatureParams, ...)`; new constants `FEATURE_COLUMNS`; new `float_cells(values) → list[str]` | How the triangulation frame was chosen, the dedup PLY path |
| `scripts/_5_postprocessing/interpolate_contacts_on_forearm.py` (changed) | Splits options; loads both PLYs and the dedup metadata; runs the correspondence check and the triangulation once per session (lazily, like `surface`); adds the dedup PLY and its metadata to the `should_process_task` inputs; runs the stale-output guard | New keyword `triangulation_ply_path: Path`; options mapping must hold `contact_features` | Feature formulas |
| `scripts/postprocess_workflow_kinect_auto.py` (changed) | Wiring | Passes `triangulation_ply_path=context.get("deduped_forearm")` to step 6 | — |
| `configs/postprocess_workflow_kinect_auto_dag.yaml` (changed) | Configuration | `interpolate_contacts_on_forearm.options.contact_features: {max_edge_factor: <Phase 0 value>}`, edited with ruamel round-trip and commented | — |
| `scripts/_4_merging/aggregate_blocks_session.py` | Unchanged; columns flow through | — | — |

```
code/src/postprocessing/contact_interpolation/
├── contact_features.py          # NEW: pure triangulation + per-row features
├── contact_feature_params.py    # NEW: options validation (max_edge_factor)
├── pipeline_stage.py            # CHANGED: per-chunk features, 6 columns, report
└── __init__.py                  # CHANGED: export the new public names
```

The review DAG keeps `InterpolationParams` unchanged. The canonical task's
`contact_features` sub-mapping is popped by the driver before
`InterpolationParams.from_options`. The parity test
`test_shipped_options_match_the_review_options` pops it too, because the review
harness computes no features.

---

## Implementation Plan

### Phase 0: Feasibility spike and choice of `max_edge_factor` (read-only on data)
**Started:** 2026-10-02 12:30
**Completed:** 2026-10-02 12:45 (spike done; **gate FAILED on G1**, stopped for Basil; see `contact-features-1khz/phase0-findings.md`)
**Goal:** measure, before any pipeline code, whether the 3-vertex rule on
snapped and morphed sets gives sensible areas (Risk R1), and choose
`max_edge_factor`.

- [x] 0.1 Write a scratch script, not in `code/`, that reproduces the triangulation and the area rule with plain numpy/scipy for 2 sessions: one single-snapshot and one multi-snapshot. Identify which is which from `forearm_pointclouds/*_registration_transforms.json`.
- [x] 0.2 Plot per-session histograms of XY edge length. Choose `max_edge_factor`, and plot the dropped triangles over the forearm.
- [x] 0.3 On anchor rows with `contact_area > 0`, compute the distribution of `area_1khz / contact_area`.
- [x] 0.4 For each filled gap, compute the dip: the min of `area_1khz` over the filled rows divided by the mean of the two anchors' `area_1khz`.
- [x] 0.5 Record the coverage: the fraction of each anchor's distinct vertices that belong to at least one complete triangle.
- [x] 0.6 Write `docs/development/plans/active/contact-features-1khz/phase0-findings.md` with the figures, the numbers and the proposed `max_edge_factor`.
- [x] 0.7 Check the **gate**, with thresholds proposed for Basil to confirm (Q2):
  - (G1) per session, median `area_1khz/contact_area` on anchors in [0.5, 2.0];
  - (G2) per session, median gap dip ≥ 0.5.

  If either fails, stop and return to Basil with the contingency options (Deviation D2).

  **Result (2026-10-02):** G1 FAILS in both sessions (median 0.387 ST18-01
  single-snapshot, 0.388 ST13-01 multi-snapshot); G2 passes (0.821, 0.657).
  Proposed `max_edge_factor = 3.0`. Stopped; Phases 1-3 not started. Details,
  the R1 confirmation for ST13-01, the stale ST18-01 reference forearm and the
  non-bitwise anchor depth are in `contact-features-1khz/phase0-findings.md`.

**Files Modified:**
- `docs/development/plans/active/contact-features-1khz/phase0-findings.md`: findings (new)

**Dependencies:** None

### Phase 1: Pure feature module and parameters
**Started:** —
**Completed:** —
**Goal:** `contact_features.py` and `contact_feature_params.py`, fully unit-tested on closed-form geometry.

- [ ] 1.1 `check_rigid_correspondence`: Kabsch via SVD with det-sign correction. It raises if the shapes differ, if N < 3, or if the residual exceeds the tolerance. The message gives the residual and the worst index.
- [ ] 1.2 `triangulate_forearm_xy`, which raises on:
  - shape mismatch, or non-finite coordinates;
  - min XY nearest-neighbour distance ≤ `min_xy_separation_mm`;
  - a qhull error (wrapped and re-raised with context);
  - unused (coplanar) points;
  - zero triangles kept after the filter.

  It computes the edge-length median over unique edges, filters, and computes
  the 3D areas from `area_frame_vertices`. It builds the CSR incidence. The
  module constant `RIGID_TOL_MM = 0.2` gets a derivation comment.
- [ ] 1.3 `compute_row_features`. It validates the inputs:
  - equal lengths, rows sorted non-decreasing;
  - `vertex_ids` in `[0, N)`;
  - finite depths and xyz.

  It then computes unique `(row, vertex)` pairs, `M @ A`, the complete
  triangles, the area via bincount, depth via `maximum.reduceat`, the multiset
  mean location and the distinct-vertex count. An empty input returns an empty
  `RowFeatures`, which is valid: it is a chunk with no rows.
- [ ] 1.4 `ContactFeatureParams.from_options`.
- [ ] 1.5 Unit tests (see Testing Plan).

**Files Modified:**
- `code/src/postprocessing/contact_interpolation/contact_features.py`: new
- `code/src/postprocessing/contact_interpolation/contact_feature_params.py`: new
- `code/src/postprocessing/contact_interpolation/__init__.py`: export the new names
- `code/tests/test_contact_features.py`: new

**Dependencies:** Phase 0 (gate passed). The module itself does not depend on the chosen factor.

### Phase 2: Stage, driver, workflow and DAG integration
**Started:** —
**Completed:** —
**Goal:** the stage writes the six columns and the report section. The driver proves the triangulation frame. Stale outputs are refused.

- [ ] 2.1 `pipeline_stage.py`:
  - add `FEATURE_COLUMNS` and `float_cells`;
  - add the `triangulation` and `feature_params` arguments;
  - in the chunk loop, after `build_depth_table_chunk`, call
    `compute_row_features` on `table` and scatter the results;
  - add the guards: a row set twice raises; a feature row with no parquet
    entry raises; a flagged interpolated row without features raises;
  - refuse an input CSV that already has any `FEATURE_COLUMNS`;
  - append the six columns after the two existing ones;
  - add the report section, including the count of rows whose set holds every
    vertex (the winding-corruption signature), which raises if > 0.
- [ ] 2.2 Driver (`interpolate_contacts_on_forearm.py`):
  - **Options.** Pop `contact_features` from the options; raise `KeyError` if
    it is absent. Validate it with `ContactFeatureParams`. Pass the rest to
    `InterpolationParams`, unchanged.
  - **Inputs.** Add the `triangulation_ply_path` argument. Require the dedup
    PLY and `forearm_dedup_metadata_path(...)` to exist, and add both to the
    `should_process_task` inputs.
  - **Triangulation.** Build it lazily once per session: load both PLYs and
    the metadata, cross-check the vertex counts and epsilon, then run
    `check_rigid_correspondence` and `triangulate_forearm_xy`.
  - **Stale-output guard.** When a block is reported up to date, read the
    output CSV header. If any `FEATURE_COLUMNS` is missing, raise
    `RuntimeError("... produced before contact features; set force_processing: true")`.
    This is not a silent skip.
- [ ] 2.3 `postprocess_workflow_kinect_auto.py`: pass `triangulation_ply_path`
  to step 6; update the flow's docstring and signature.
- [ ] 2.4 DAG YAML: add the commented `contact_features` block with the
  Phase 0 value, edited with ruamel.yaml round-trip. Update the step 6 comment
  to list the six columns.
- [ ] 2.5 Update the tests:
  - `_options()` and the driver tests in
    `test_postprocess_contact_interpolation_stage.py` (`build_block` must also
    write a dedup PLY plus metadata; it may be the same grid under a known
    rigid transform);
  - the parity test pops `contact_features`;
  - the new integration tests.

**Files Modified:**
- `code/src/postprocessing/contact_interpolation/pipeline_stage.py`: features per chunk, columns, report
- `code/scripts/_5_postprocessing/interpolate_contacts_on_forearm.py`: options split, triangulation, inputs, stale guard
- `code/scripts/postprocess_workflow_kinect_auto.py`: step 6 parameter
- `configs/postprocess_workflow_kinect_auto_dag.yaml`: `contact_features.max_edge_factor`
- `code/tests/test_postprocess_contact_interpolation_stage.py`: fixtures, parity test, integration tests

**Dependencies:** Phase 1

### Phase 3: Recompute, verify, document
**Started:** —
**Completed:** —
**Goal:** the outputs of the 11 sessions carry the columns. The manual checks are recorded and the docs are current.

- [ ] 3.1 Set `force_processing: true` on `interpolate_contacts_on_forearm`
  and `aggregate_session`, run the postprocess workflow over the 11 sessions,
  then reset both to `false`. Record the runtime and peak RSS against the
  3.32 h and 3.47 GB baseline.
- [ ] 3.2 Run the manual verification (Testing Plan) and record it in the
  changelog.
- [ ] 3.3 Do the documentation tasks (Documentation Plan).

**Files Modified:**
- `docs/changelogs/contact-features-1khz.md`: new
- `code/src/postprocessing/contact_interpolation/README.md`: new section "Contact features at 1 kHz", and the outputs table
- `docs/development/knowledge-base/note-spatial-alignment-pipeline.md`: fix C4 (PCA forearm comes from the deduped PLY)
- `CLAUDE.md`: line 47 (local only; see Documentation Plan)

**Dependencies:** Phase 2

---

## Testing Plan

All tests go under `code/tests/` and rely on the existing `conftest.py` stubs.
`test_contact_features.py` imports only numpy, scipy and pandas, and loads the
module the way `test_contact_interpolation.py` does.

### Unit Tests (`test_contact_features.py`)
- [ ] **Flat grid, full set.** On an (n+1)×(m+1) planar grid with spacing s,
      every vertex in the set gives area = n·m·s² (to 1e-9 relative).
- [ ] **Single triangle.** Three vertices (0,0,0), (1,0,0), (0,1,0) give
      area 0.5. Any 2 of them give 0.0, with depth and location still defined.
- [ ] **Missing vertex.** On a 3×3 grid (4 squares, 8 triangles) with the
      centre vertex removed from the set, area = 0. With a corner vertex
      removed, area = 4s² − (area of the triangles incident to that corner).
      The expected value is computed from the known triangulation, so the
      test does not depend on qhull's diagonal choice.
- [ ] **Non-planar surface.** On z = a·x (an inclined plane), area =
      n·m·s²·√(1+a²). The XY triangulation is combined with 3D areas.
- [ ] **Rigid invariance.** Area, depth and distinct counts are equal on
      `area_frame = R·xy_frame + t` (random proper R, fixed seed) and on
      identity. Location transforms covariantly.
- [ ] **Depth.** max |d| over mixed signs, e.g. [-0.3, -1.25, 0.2] gives 1.25.
      A duplicate vertex with a deeper value yields the deeper value.
- [ ] **Location.** The multiset mean includes duplicates; it is checked
      against a hand-computed value.
- [ ] **Duplicates cannot complete a triangle.** A row with entries
      {v0, v0, v1} (two distinct vertices) gives area 0.
- [ ] **Multiple rows in one call, non-contiguous row ids.** Rows [3, 3, 3,
      7, 7, 7, 7] produce `RowFeatures.rows == [3, 7]` with independent
      values.
- [ ] **Long-edge filter.** Two 2×2-cell patches 50 mm apart (the hull bridges
      them):
  - with `max_edge_factor = 3` the bridging triangles are dropped, and a set
    containing all vertices of both patches has area 2·4s²;
  - without effective filtering (factor 1e6) the area is larger by the
    bridging area;
  - diagnostics report the right dropped count.
- [ ] **XY non-single-valued raises.** Two vertices 0.3 mm apart in XY (with
      different z) and `min_xy_separation_mm = 0.5` raise `ValueError`.
- [ ] **Correspondence raises.** A dst that is src rigidly moved, plus 0.5 mm
      noise on one vertex, raises at tolerance 0.2. Pure rigid motion plus
      0.1 mm rounding passes.
- [ ] **Degenerate input raises.** Collinear XY, fewer than 3 vertices,
      vertex id out of range, unsorted rows, non-finite depth.
- [ ] **Empty input** returns an empty `RowFeatures`.
- [ ] **Options.** `ContactFeatureParams.from_options`:
  - missing key, unknown key or `None` → `KeyError`;
  - bool or str → `TypeError`;
  - value ≤ 1 → `ValueError`.
- [ ] **`float_cells`.** It round-trips bitwise through `pd.read_csv(...,
      float_precision="round_trip")`, and NaN maps to the empty string.

### Integration Tests (`test_postprocess_contact_interpolation_stage.py`)
- [ ] **End to end on a synthetic block.** Use `build_block` with
      `exact_grid=True` and a dedup PLY that is the grid under a known
      rotation and translation.
  - The six columns are present, after `contact_points_is_interpolated` and
    `in_valid_touch`.
  - Finite exactly on rows with parquet entries, NaN elsewhere.
  - `contact_detected_1khz ∈ {1.0, NaN}`.
- [ ] **30 Hz columns are byte-identical.** Stripping the last 6 fields of
      every line reproduces the previous stage CSV, i.e. the input plus the
      two existing columns. This extends
      `test_stage_csv_is_the_input_plus_the_flag_and_touch_columns`.
- [ ] **Anchor parity.** On anchors, `contact_depth_1khz == contact_depth`
      bitwise and the location agrees within 1e-3 mm. The fixture's
      `contact_depth` and `contact_location_*` must be built consistently
      with its sidecar.
- [ ] **Known filled-row value.** On one filled row of a single-finger
      fixture, the area equals the closed-form value for the morph's vertex
      set, recomputed in the test from the parquet.
- [ ] **Chunking invariance.** `chunk_rows=1` gives the same output files as
      the default chunking, byte for byte for the CSV.
- [ ] **Report.** The report has a `contact_features` section with the
      expected keys, and residual ≤ 0.2.
- [ ] **Driver input errors.**
  - It raises when the dedup PLY or its metadata is missing.
  - It raises when `contact_features` is missing from the options.
  - It raises when the dedup PLY vertex count differs.
  - It raises when the dedup PLY is not rigidly related to the RF-centred PLY
    (e.g. one vertex moved by 1 mm).
- [ ] **Stale-output guard.** Write outputs without the feature columns (a
      CSV header lacking them, newer mtime). The driver run with
      `force_processing=False` raises a `RuntimeError` naming
      `force_processing`.
- [ ] **Aggregation.** `aggregate_session` on two blocks carries the six
      columns with equal values (extends
      `test_aggregate_session_concatenates_csvs_and_depth_fields`).
- [ ] **Unchanged neighbours.** `test_shipped_options_match_the_review_options`
      passes after popping `contact_features`. The review SHA tests
      (`REVIEW_CSV_SHA256`) are unchanged, because the review harness does not
      compute features.

### Manual Verification
- [ ] **Anchor area vs 30 Hz `contact_area` on real sessions** (Phase 0, then
      again on final outputs). Expect **systematic but bounded** differences.
      The 30 Hz area is summed over the per-frame Kinect forearm mesh's
      triangles, before dedup and before snapping. The 1 kHz area is summed
      over a Delaunay of the deduped unified cloud, with the set snapped by XY
      nearest vertex. Dedup collapsing (ε = 0.5 mm), the different
      connectivity, and interleaved snapshots in multi-snapshot sessions all
      shift it.
  - Report the median ratio and its IQR per session.
  - A tight ratio distribution near 1 for single-snapshot sessions is
    expected. A lower ratio in multi-snapshot sessions is the R1 signature.
- [ ] **Depth parity.** `contact_depth_1khz == contact_depth` on 100 % of
      anchor rows with entries, in every session (script over the aggregated
      CSVs).
- [ ] **One touch, plotted.**
  - Take one single-finger and one whole-hand touch per category.
  - Plot `contact_area_1khz`, `contact_depth_1khz` and
    `contact_location_x/y/z_1khz` at 1 kHz, with the 30 Hz values overlaid as
    markers.
  - Check continuity across anchors: no sawtooth at 30 Hz beyond what the
    gap-dip metric (Phase 0, G2) predicts.
  - Save as PNG with `savefig`.
- [ ] **Dropped triangles.** For each session, plot the triangles dropped by
      the long-edge filter over the forearm. They must lie only on the hull,
      across concavities or across holes.

### Edge Cases
- [ ] A row with 1 or 2 distinct vertices: area 0.0, depth and location finite.
- [ ] A row with ≥ 3 distinct vertices but no complete triangle (a sparse
      set): area 0.0.
- [ ] Measured duplicates on an anchor (`test_measured_rows_are_the_sidecar_rows_verbatim_with_duplicates`
      fixture): area is unaffected, and the location equals the multiset
      mean.
- [ ] Anchors outside the nerve span (`test_rows_outside_the_nerve_span_are_not_emitted`
      fixture): NaN in all six columns, while `contact_area` keeps its 30 Hz
      value.
- [ ] Anchor with an empty contact cell: NaN in all six (`contact_area` is 0
      at 30 Hz; the difference is intended and documented).
- [ ] Session with RF-centring pass-through (`coordinate_space =
      pca_calibrated`): the correspondence check still passes, because the
      transform is still rigid.
- [ ] `touch_scope: any`: features are computed on all filled rows, with no
      special case.

---

## Documentation Plan

- [ ] **`CLAUDE.md:47`.** Replace "(Haonan's geodesic contact-point
      interpolation, review workflow only, not yet in the canonical chain)"
      with: "(Haonan's geodesic contact-point interpolation; runs in the
      canonical chain as step 6 `interpolate_contacts_on_forearm`, between
      `center_on_receptive_field` and `aggregate_session`, and computes the
      `*_1khz` contact features)". **Note:** `CLAUDE.md` is git-ignored
      (`.gitignore:147`), so this is a local edit and cannot be committed.
      Record it in the changelog so the edit is not lost.
- [ ] **`code/src/postprocessing/contact_interpolation/README.md`.** Add a
      section "Contact features at 1 kHz" covering the definitions, the
      triangulation frame and why it is used, NaN vs 0, the parameter, and
      the report keys. Update the outputs table at line 407.
- [ ] **`docs/development/knowledge-base/note-spatial-alignment-pipeline.md`.**
      Correct C4: the PCA forearm comes from `forearm_deduped/`, and the
      stage is `calibrate_pca_xyz`. Add a line under C5 saying the RF-centred
      XY is not guaranteed single-valued.
- [ ] **New KB note `note-xy-triangulation-frame.md`.** XY Delaunay is valid
      only in the dedup frame; give the proof sketch and the
      correspondence-check pattern. Add it to the KB `README.md` index.
- [ ] **Changelog `docs/changelogs/contact-features-1khz.md`.** Include:
  - the new columns;
  - the recompute statistics (runtime, RSS, rows with features, the area-0
    share);
  - the Phase 0 numbers;
  - the anchor parity results;
  - the reprocessing note for the analysis repository.
- [ ] **Inline docstrings.** Cover the sparse triangle-completion trick and
      the `RIGID_TOL_MM` derivation.
- [ ] **Optional, Basil's call.** The untracked
      `docs/for-collaborators/contact-interpolation-outputs.md` could get a
      paragraph on the new columns.

---

## Rollback Plan

1. **Before merge.** Each phase is its own commit (or commits), so revert
   Phase 2's commits to return to today's stage. Phase 1 is inert without
   Phase 2.
2. **Data.**
   - The change is additive: six CSV columns and report keys.
   - No migration, and no parquet schema change.
   - Consumers that select columns by name are unaffected.
   - Outputs produced by this branch stay readable by the previous code (the
     review harness uses `usecols`, `review_stage_source.py:98-109`).
   - Rolling back the code without recomputing leaves extra columns in the
     outputs. That is harmless, but the old code would refuse to re-run on
     them only if a guard checks for unknown columns; none does.
   - To restore bit-identical old outputs, recompute with
     `force_processing: true` on the reverted commit (~3.3 h).
3. **Procedure.**
   - `git revert` the Phase 2 and Phase 3 commits on
     `feature/contact-features-1khz`; Phase 1 is optional to keep.
   - Restore the `contact_features` block removal in the DAG YAML with
     ruamel.
   - Recompute only if byte-identical old outputs are required.

---

## Risks and Mitigations

| ID | Risk | Likelihood | Impact | Mitigation |
|----|------|-----------|--------|------------|
| R1 | **Sparse sets relative to the triangulation.** In multi-snapshot sessions the unified cloud interleaves several snapshots. Contact vertices from one snapshot snap by XY to a subset of survivors, so many Delaunay triangles mix covered and uncovered vertices and fail the 3-vertex rule. Area is underestimated, possibly severely. The same holds for morphed sets, where paths coalesce on fewer vertices. | Med–High (hypothesis from `register_session_forearms.py:38-46` and `project_contacts_onto_forearm.py:154-157`; not measured) | High: the area is biased low | Phase 0 measures it per session (G1, G2, coverage) before any code. If the gate fails, stop and choose a D2 option with Basil. |
| R2 | **Flicker** of the 3-vertex rule on morphed sets: area dips mid-gap, a 30 Hz sawtooth. | Med | Med | The Phase 0 gap-dip metric; the per-touch plots; `n_distinct_vertices` per row in the report summary. |
| R3 | **XY not single-valued** in the triangulation frame. | Low in the dedup frame (guaranteed by DBSCAN), High in the RF frame | High | D1 (dedup frame) plus the assertion. A violation raises. |
| R4 | **Long hull triangles** counted across concavities or holes. | Med (whole-hand) | Med | The required `max_edge_factor` filter, the Phase 0 plots, and the dropped count in the report. |
| R5 | **Dedup PLY and RF PLY not in vertex correspondence.** Possible after a manual re-run of one stage, or if the KB note's (stale) C4 path ever came back. | Low | High | Count, epsilon and Kabsch checks raise. |
| R6 | **Performance.** About 1.05 × 10⁹ entries in total, with ~6 incident triangles per vertex, gives ~6 × 10⁹ `(row, tri)` incidences. The sparse product per 2 M-entry chunk has ~12 M non-zeros (~200–300 MB transient). Estimated at ~10–20 min added over the 11 sessions. **Unverified estimate.** | Med | Low–Med | The sparse product and bincount are fully vectorised, with no Python loop per row. Memory is bounded by the existing chunks. Runtime and RSS are measured in 3.1 against the success criterion. If it is exceeded, profile `np.unique` vs a sort-based key. |
| R7 | **Re-run cost.** Any `max_edge_factor` change re-runs the morph (~3.3 h), because the features are in the same task. | Med | Low | Fix the factor in Phase 0, before the full recompute. Alternative B remains available if iteration is needed. |
| R8 | **Stale outputs silently skipped**, because `should_process_task` compares mtimes only. | High without the guard | Med | The header guard in the driver raises (Phase 2.2). |
| R9 | **Upstream redefinition.** `pending/hand-side-contact-detection.md` redefines the 30 Hz contact features upstream. | Low (not scheduled) | Med | Out of scope. If it lands, recompute; the anchor parity checks will show the change. |
| R10 | **Grid quantisation.** Area moves in steps of about half a cell (s²/2), and qhull's tie-break on co-circular grid points decides some diagonals. | High (inherent) | Low | Document it in the README. Tests avoid depending on the diagonal choice. |
| R11 | **Ambiguous `contact_detected_1khz`.** It holds only {1, NaN}, which is redundant with `contact_area_1khz.notna()`, while the existing `contact_detected` is sample-and-hold. | High | Low | Q1 for Basil. Document the semantics in the README and the changelog. |

---

## Deviations from the user decisions (flagged)

- **D1 (proposed, mechanism-level; U1).** U1 says to triangulate the
  `forearm_rf_centered` PLY in XY. This plan triangulates the **same vertex
  set** in the **dedup frame's XY** (`forearm_deduped/<session>_forearm.ply`)
  and computes the 3D areas with RF-centred coordinates.
  - **Why it is forced:** the PCA rotation `R1` tilts the Z axis, so the
    RF-centred cloud is not guaranteed single-valued in XY (check a). An XY
    Delaunay there could fold.
  - **What is kept:** vertex identity is preserved by index and proved by the
    rigid correspondence check. The rule, the area formula and "once per
    session" are unchanged.
  - **Alternative if Basil rejects D1:** triangulate in RF-centred XY and
    raise when a fold is detected. That check would compare the triangle
    orientation signs in RF XY with those in dedup XY, so it needs the dedup
    PLY anyway.
- **D2 (contingent; only if the Phase 0 gate fails).** Options for Basil, none
  pre-selected:
  - (i) close the contact set on the triangulation (add a vertex whose
    neighbours are all in the set) before applying the 3-vertex rule;
  - (ii) count triangles with ≥ 2 vertices in the set;
  - (iii) accept the bias and document it per session.

  Each departs from the 30 Hz definition to a different degree. None is
  implemented without a decision.

## Resolved decisions (2026-10-02)

Orchestrator decisions taken under Basil's "implement auto" instruction:

- **Q1 RESOLVED:** keep `contact_detected_1khz` as decided (option a): 1 where
  a point set exists, NaN otherwise.
- **Q2 RESOLVED:** the proposed Phase 0 gate thresholds are accepted: G1 per
  session median `area_1khz/contact_area` on anchors in [0.5, 2.0]; G2 per
  session median gap dip ≥ 0.5.
- **Q3 RESOLVED:** location = mean over all entries, duplicates included
  (multiset).
- **Q4 RESOLVED:** suffix `_1khz`.
- **Q5 RESOLVED:** new branch `feature/contact-features-1khz` cut from
  `feature/contact-interpolation` (done).
- **D1 ACCEPTED:** triangulate in dedup-frame XY, areas in RF-centred 3D.
- **D2 NOT CHOSEN:** if the Phase 0 gate fails, stop and report the numbers;
  no contingency is selected automatically.

## Open Questions (need Basil's decision)

- **Q1: `contact_detected_1khz` semantics.** Under U3 it is 1.0 or NaN, which
  duplicates `contact_area_1khz.notna()`. Options:
  - (a) keep it as decided;
  - (b) 0.0 on anchor rows inside the nerve span whose Kinect frame observed
    no contact, NaN in gaps (this distinguishes an observed no-contact from
    unknown);
  - (c) drop the column.

  The plan implements (a) unless told otherwise.
- **Q2: Phase 0 gate thresholds.** G1: median anchor ratio in [0.5, 2.0].
  G2: median gap dip ≥ 0.5. These are proposals.
- **Q3: Location over the multiset or the distinct set on anchors.** The
  multiset reproduces the postprocessing `contact_location_*` exactly; the
  distinct set is more "geometric". The plan uses the multiset.
- **Q4: Column names.** `*_1khz` as proposed. The alternatives are
  `*_interpolated`, which is misleading because anchors are included, or a
  definition-based suffix such as `*_surface`. The existing per-row 1 kHz
  columns use descriptive names (`contact_points_is_interpolated`,
  `in_valid_touch`); no `_1khz` suffix exists yet in the codebase.
- **Q5: Branch strategy.** See below.

## Relation to the active plan, and branch recommendation

`active/contact-interpolation-import.md` has all its phases done and is
awaiting Basil's review. Its PR description is drafted, it has not been pushed,
and it is not merged into `dev`.

**Recommendation:** a **new plan on a new branch**,
`feature/contact-features-1khz`, cut from `feature/contact-interpolation`
(Base Branch above).
- It adds a feature and a DAG option that the import's PR has not reviewed.
  Folding it into the active plan would reopen a finished, recomputed and
  documented scope and enlarge an already 34-commit PR.
- Trade-off: a stacked branch must be rebased if the import PR changes under
  review.
- The alternative is to wait until the import merges into `dev`, then branch
  from `dev`. That is cleaner history but it blocks this work.
- Either way, `/plan-finish` merges with `--no-ff`.

---

## Timeline

| Phase | Estimated Effort | Dependencies |
|-------|-----------------|--------------|
| Phase 0: spike, `max_edge_factor`, gate | 0.5–1 day | None |
| Phase 1: pure module + unit tests (~250 LOC + ~300 LOC tests) | 1 day | Phase 0 gate |
| Phase 2: stage/driver/workflow/DAG + integration tests (~150 LOC changed + ~200 LOC tests) | 1 day | Phase 1 |
| Phase 3: recompute (~3.5–4 h unattended), verification, docs | 0.5–1 day | Phase 2 |

---

## References

- Related plans:
  - `docs/development/plans/active/contact-interpolation-import.md` and its `decision-log.md` (Decisions L, M, U, 54)
  - `docs/development/plans/pending/hand-side-contact-detection.md` (R9)
  - `docs/development/plans/ideas/harden-depth-field-interpolation.md`: the features use the stage parquet, not `interpolate_depth_field.py`
  - `docs/development/plans/ideas/contact-points-surface-region-interpolation.md` and `ideas/contact-point-forearm-spatial-discrepancy.md`: filled points are PLY vertices by construction
- Changelog: `docs/changelogs/contact-interpolation-import.md`
- Code:
  - `code/src/preprocessing/motion_analysis/tactile_quantification/model/contact_depth_field.py:116-123,254-268`
  - `code/scripts/_5_postprocessing/project_contacts_onto_forearm.py:203-227`
  - `code/src/postprocessing/contact_interpolation/pipeline_stage.py`
