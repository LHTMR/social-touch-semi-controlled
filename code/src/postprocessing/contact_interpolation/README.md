# contact_point_interpolation

Standalone tool for filling the empty rows that appear in `contact_points` after the
kinect contact data is merged with the higher-rate neural recording (one kinect frame
lands on a row, the next ~32 rows are empty). Self-contained — independent of the main
pipeline.

**Guarantee:** every interpolated point is an actual vertex of the forearm point cloud,
so no interpolated contact can fall outside the point-cloud domain or cut through the arm.

## Layout

```
code/   surface_morph.py                shared: graph, geodesics, clustering, the morph
        interpolate_contact_points.py   morphs contact positions
        interpolate_depth_field.py      morphs the per-vertex penetration depth
data/   2022-06-14_ST13-01/             example session
          blocks/                       the merged block CSVs the tool reads
          blocks_rf_centered/           receptive-field-centred variant (PCA space)
          forearm_pointclouds/          the scaffold PLY
plot/   (visualisations, added later)
```

## Method

Contacts are morphed from one kinect frame to the next *along the forearm surface*:

1. kNN graph over the forearm cloud `S` (edge weight = euclidean distance to the
   neighbour) — shortest paths through it approximate geodesic distance on the surface.
2. Contacts of both endpoints are snapped onto `S`.
3. Each endpoint's contacts are split into contiguous patches, and the patches of one
   endpoint are paired with those of the other (see **Contact mode** below).
4. Dijkstra from every endpoint-1 contact gives the geodesic cost matrix to the
   endpoint-2 contacts, keeping predecessors so the paths can be rebuilt.
5. Contacts are paired with the Hungarian algorithm *within each paired patch*; leftovers
   on the larger side attach to their cheapest counterpart (contact splits / merges).
6. Each pair is walked a fraction `t` along its path by arc length, snapping to the
   vertex there.

Using geodesic rather than straight-line distance is what keeps points on the surface —
a contact never tunnels through the forearm.

## Contact mode (one finger vs whole hand)

A one-finger touch leaves a single blob on the arm. A whole hand leaves **2–4 separate
finger patches** with gaps between them, and those patches merge and split from frame to
frame. Matching all contacts in one pool lets points drift out of one finger and into the
next, smearing material across the gaps — on this dataset **7.9 %** (tap) / **3.6 %**
(stroke) of all matched pairs jumped between fingers, travelling a median of 10–12 mm and
up to 76 mm across the arm.

So contacts are clustered (single linkage at `--cluster-eps`, default 4 mm) and the morph
is confined to *corresponding* clusters. Which regime a block is in is decided **once per
block** from its early contact frames and then held fixed:

| mode | behaviour |
|---|---|
| `single` | the whole patch is one group. A lone finger patch can briefly break in two from sensor noise; clustering it would only add jitter. |
| `multi` | every frame is clustered, and clusters are paired before contacts are matched. |

When two clusters **merge** into one (or one **splits** into two), the shared cluster is
divided between its claimants along a geodesic nearest-cluster boundary — a merge closes
the gap from both sides instead of teleporting points across it.

Detection uses the first 200 anchor frames and asks how often a frame holds ≥ 2 substantial
patches (≥ 5 % of the frame's points): ≥ 25 % of frames → `multi`. It reads the regime off
many frames rather than the first one because a whole-hand frame legitimately collapses to
one patch at the very start and end of a tap, when only part of the hand is down. Override
with `--contact-mode single|multi`.

On this session the detector agrees with the recorded `contact_area_metadata` on all four
blocks; that column is logged next to the decision as a cross-check but never drives it
(other datasets may not carry it).

## Gap rule

Interpolation happens **only between two consecutive kinect samples that both have
contacts**. If consecutive non-empty rows are further apart than `--max-gap`, a kinect
sample in between was genuinely empty (contact ended), so that span is left empty
instead of being interpolated through.

## Which PLY

Use the session-level cloud, e.g. `data/2022-06-14_ST13-01/forearm_pointclouds/2022-06-14_ST13-01_unified_registered.ply`
(one per experiment, ~3.7k points, with normals). The per-block files
(`..._block-orderNN_kinect_frames_*.ply`) are individual per-frame extractions; the
unified file is the registered forearm-of-reference for the whole session.

> The PLY and the contact CSV must be in the **same coordinate frame**. `_unified_registered.ply`
> is in the registered (pre-PCA) frame — if your contacts are PCA-calibrated, use the
> matching `forearm_pca_calibrated` PLY instead.

## Usage

```bash
python code/interpolate_contact_points.py \
    --ply      data/2022-06-14_ST13-01/forearm_pointclouds/2022-06-14_ST13-01_unified_registered.ply \
    --contacts data/2022-06-14_ST13-01/blocks/*_merged_data.csv \
    --outdir   out/
```

For the merged ST13-01 blocks, use `--max-gap 50` (the single-frame gap is 33 **or** 34,
so 33 is slightly too strict). Larger gaps mean an intervening kinect frame was empty.

Options: `--column` (default `contact_points`), `--max-gap` (default `33`), `-k` (default
`10`), `--precision` (default `1` decimal; `-1` for full precision), `--time-col` (default
`time_nerve`; `none` to omit), `--contact-mode` (`auto` / `single` / `multi`, default
`auto`), `--cluster-eps` (default `4.0`, in the data's units), `--min-cluster-size`
(default `3` points).

## Output

One CSV per input block, `<input-stem>_contact-interpolated.csv`, with two columns:

| column | |
|---|---|
| `time_nerve` | the dense neural-rate timestamp for each row (for easy alignment with the nerve signal) |
| `contact_points_interpolated` | same row count and cell format as the input (`[[x y z] ...]` or `[]`) |

Same row count as the input; the time column is copied straight from the merged CSV so the
output lines up row-for-row with the neural data. Use `--time-col none` for contacts only.

- **Anchor rows** (kinect frames that carry a measurement) keep the **original measured
  contacts** (only rounded), unchanged.
- **Interpolated rows** are snapped to the forearm cloud, so they lie on the surface.
- Coordinates are rounded to `--precision` decimals (default 1 = 0.1 mm, matching the
  input) to keep files reasonable — full-precision output is several × larger.

Outputs are large (hundreds of MB per block) and are **regenerated by running the tool**,
so they are git-ignored rather than committed.

## Depth field

`contact_points` is not the only column with holes. The depth field
(`*_contact_depth_field_pca-xyz.parquet`) is measured on the same kinect frames, so on
the neural timeline it is a value every ~33 rows and nothing in between —
`contact_depth` and `contact_area` in the merged CSV sit on exactly the 3.0% of rows
that carry a `frame_index`.

`code/interpolate_depth_field.py` fills it with the *same* morph. `surface_morph.py`
returns one surface path per matched contact, whose first vertex is the source and last
is the target, so at fraction `t` the position follows the geodesic while the depth is
blended linearly between the two endpoint values. A point gets deeper or shallower as it
slides across the arm, and never leaves it.

```bash
S=data/2022-06-14_ST13-01
python code/interpolate_depth_field.py \
    --ply    $S/2022-06-14_ST13-01_forearm.ply \
    --fields $S/blocks_rf_centered/*_contact_depth_field_pca-xyz.parquet \
    --merged $S/blocks_rf_centered/*_merged_data_pca-xyz.csv \
    --outdir output/depth_field
```

Note the PLY: `vertex_id` indexes the **deduplicated** `<session>_forearm.ply` (1807
vertices), not `_unified_registered.ply`. The tool refuses to run if the vertex count
disagrees with the parquet's `reference_ply_vertex_count`.

Two differences from the contact tool:

- **Gap rule is exact, not heuristic.** The parquet carries `frame_index`, so adjacent
  kinect samples are exactly those differing by 1; anything larger means an intervening
  frame recorded no contact. No `--max-gap` row guess is needed. On all four example
  blocks this reproduces the contact tool's span structure *exactly* — same rows filled,
  same spans skipped.
- **Duplicates are reduced first.** These files carry several rows per
  `(frame_index, vertex_id)` with differing depths, so `--aggregate` (default `min` =
  deepest) collapses them. That matches the pipeline's own summary: the CSV's
  `contact_depth` is exactly `-min(signed_depth_mm)` over the frame. Output has a unique
  `(row, vertex_id)`, unlike the input.

Output is one parquet per block, long form, carrying the input's metadata forward plus
how it was filled:

| column | |
|---|---|
| `row` | index into the merged CSV / neural timeline |
| `time_nerve` | dense timestamp, for aligning to the nerve signal |
| `x, y, z` | vertex position, same space as the input |
| `signed_depth_mm` | negative = penetrating, as the input |
| `vertex_id` | index into the reference forearm PLY |
| `is_measured` | `True` on kinect-frame rows, `False` on filled rows |

Measured rows carry the original depths unchanged (verified: max difference 0.00e+00 over
150,525 rows, and the field's peak reproduces the CSV's `contact_depth` to 0.000000 mm).
Roughly 20–90 MB per block, so it lands in the git-ignored `output/`. To view one with
`plot_contact_depth_field.py`, rename `row` → `frame_index` and `time_nerve` → `time_s`.

## Verification

`code/interpolate_test.py` renders a quick visual check: for each block it picks a few
random single touches (`single_touch_id`) and plots the xy contact cloud during each touch,
**original (left) vs interpolated (right)**, coloured by relative time within the touch.
One figure per block in `plot/`.

```bash
python code/interpolate_test.py            # uses data/, output/, writes to plot/
```

The interpolated panel should sit in the same footprint as the original (on-surface), be
denser, and show a continuous time sweep. Committed examples are in `plot/`.

`code/interpolate_video.py` additionally writes small 3D **videos** — for each block it
picks 5 random touches and shows the contact patch evolving inside a fixed 3D grid box,
with an accumulating trail. The original stair-steps between the few kinect frames; the
interpolated glides continuously. Points are coloured **per contact patch**, using the
same clustering the interpolation uses, so on a whole-hand block you can check by eye that
each finger keeps its own colour and the gaps between fingers stay open
(`--no-cluster-colors` for one flat colour).

Each touch is written on two timelines, one per sub-folder, under the same file name:

| folder | |
|---|---|
| `unaligned/` | rows sampled evenly across the touch. Anchors are 33–34 rows apart and the sampling step rarely divides that, so the held original steps at uneven frame counts (10, 11, 10, 11 …). |
| `aligned/` | a fixed number of frames **inside each anchor interval**, so every anchor lands exactly on a frame and the original steps at a perfectly regular cadence. Spans the first to last anchor rather than the whole touch. Skipped for touches with < 2 anchors. `--no-aligned` to omit. |

Both share one view and one patch-colour axis, so all four videos of a touch are directly
comparable. Note the original is a **backward** hold — between anchors it shows the last
measurement, so it trails the interpolated by up to one kinect frame (~33 rows). That is a
real property of uninterpolated data, not a rendering error.

```bash
python code/interpolate_video.py           # writes plot/videos/{unaligned,aligned}/*.mp4 (git-ignored)
```

> Both scripts render with Pillow (plots) and OpenCV (videos, mp4v), doing their 3D
> projection with element-wise math rather than matplotlib. That was originally forced by
> a broken BLAS in the reference environment, where numpy's matmul — and therefore every
> matplotlib transform — segfaulted. That is **fixed** (see `environment.yml`: numpy must
> come from pip, not conda-forge), so new code may use matplotlib; these two scripts keep
> their renderers because they work. Videos are regenerable, so they are git-ignored.

## Requirements

`numpy`, `pandas`, `scipy`, `open3d` (tool); plus `Pillow` (plots) and `opencv-python`
(videos); plus `pyarrow` and `matplotlib` for `code/plot_contact_depth_field.py`.

```bash
conda env create -f environment.yml     # pinned, known-good set
conda activate social-touch
```

> `environment.yml` installs numpy from **pip**, not conda-forge. This is deliberate — the
> conda build links the environment's shared BLAS shim and segfaults on any matmul once
> that shim drifts out of step. See the comments in the file.

---

## In-repo usage

*Added by Basil, 2026-09-23. Everything above is Haonan's README as imported
(source commit `e4c2649`). It describes his standalone layout (`code/`, `data/`,
`plot/`, `--max-gap`). In this repository the tool lives in
`code/src/postprocessing/contact_interpolation/`, has no data folder, and follows
the rules below. Plan: `docs/development/plans/active/contact-interpolation-import.md`.
Import record: `docs/changelogs/contact-interpolation-import.md`.*

| module | origin | role |
|---|---|---|
| `surface_morph.py` | Haonan, hardened | graph, on-demand geodesics, clustering, matching, the morph |
| `interpolate_contact_points.py` | Haonan, hardened | fills the gaps of `contact_points` and carries each point's depth |
| `interpolate_depth_field.py` | Haonan, hardened | fills the gaps of the per-vertex depth field (standalone tool, not wired) |
| `review_video.py` | Haonan's `interpolate_video.py`, renamed | side-by-side review renderer (OpenCV projection, no OpenGL) |
| `interpolation_rules.py` | Basil | anchor/gap rule, nerve-recorded span, on-surface and vertex checks, depth rules |
| `review_touches.py`, `review_tasks.py` | Basil | touches, chapters, `review_index.csv`; the two file-level tasks |
| `interpolation_params.py` | Basil | the eight required interpolation options, validated once (`InterpolationParams.from_options`) |
| `pipeline_stage.py` | Basil | file-level task of the canonical stage `interpolate_contacts_on_forearm` |
| `interpolated_depth_field_io.py` | Basil | writer/reader of the stage's parquets (block v3, session v2; older versions refused with a message to recompute) |

`interpolate_test.py`, `inspect_rf_centered.py` and `plot_contact_depth_field.py`
were not imported.

### Pipeline stage `interpolate_contacts_on_forearm`

Since Phase 5 (Basil's decision, Decisions L-S of the plan) interpolation is a
canonical postprocessing stage of `configs/postprocess_workflow_kinect_auto_dag.yaml`,
between `center_on_receptive_field` and `aggregate_session`. Driver:
`code/scripts/_5_postprocessing/interpolate_contacts_on_forearm.py`; task:
`pipeline_stage.interpolate_block_on_forearm`.

- **Inputs:** `blocks_rf_centered/<block>_merged_data_pca-xyz.csv` + its
  `_contact_depth_field_pca-xyz.parquet`, and `forearm_rf_centered/<session>_forearm.ply`.
- **Outputs,** in `3_merged/<session>/blocks_contact_interpolated/`, per block:
  - the CSV under its input name, byte for byte the input plus seven columns,
    in this order:
    `contact_points_is_interpolated` (bool), `in_valid_touch` (int: the
    row's validated touch, 0 = none; `single_touch_id` on Kinect-frame rows,
    carried forward over the 1 kHz rows up to the next frame, 0 before the
    first frame; plan Decision 54), and the five 1 kHz contact features
    `contact_area_1khz`, `contact_depth_1khz`, `contact_location_x_1khz`,
    `contact_location_y_1khz`, `contact_location_z_1khz`,
    `contact_depth_along_normal_1khz` (float; see
    "Contact features at 1 kHz" below). `contact_points` and the 30 Hz feature
    columns are never overwritten; no string point or depth column is added;
  - the measured sidecar, a byte copy under its own name (so
    `depth_field_path_for_csv` and the viewers keep working);
  - `<block>_contact_depth_field_interpolated_pca-xyz.parquet`, schema
    `contact_depth_field_interpolated` v3: `row` int32, `time_nerve` float64,
    `x/y/z` float32, `signed_depth_mm` float64, `vertex_id` int32, `is_measured`
    bool, `touch_id` int32 (the row's `in_valid_touch`). Measured rows are the sidecar's rows of that frame, verbatim and in
    order (duplicates kept), with `row` = the anchor's CSV row; filled rows hold
    one entry per `(row, vertex)` of the morph, depth blended deepest-wins. Rows
    left empty or outside the nerve-recorded span have no entry. Metadata:
    `coordinate_space`, `reference_ply`, `reference_ply_vertex_count`,
    `dedup_epsilon`, `units`, `sign_convention`, `pipeline_stage` carried from
    the sidecar, plus `schema`, `schema_version`, `source_schema_version`,
    `gap_counts`, `contact_mode`, `param_*`, `source_commit` (`e4c2649`),
    `merged_csv`. Read with `read_block_depth_field` (raises on an unknown
    schema, version, column, dtype or value);
  - `<block>_merged_data_pca-xyz_interpolation_report.json`: `session`,
    `block`, `created`, `runtime_s`, `source_commit`, `inputs`, `outputs`,
    `forearm_vertex_count`, `n_rows`, `n_anchor_rows`, `n_rows_interpolated`,
    `n_rows_in_valid_touch`, `interpolated_depth_field_rows`, `gap_counts`,
    `contact_mode`, `params`, `coordinate_space`, `depth`, and
    `contact_features_1khz` (below).
- The parquet is built from the morph's long-form table
  (`interpolate_contact_morph` -> `ContactMorph.table`), the same record the
  review CSV's string cells are derived from; per row, the stage asserts that
  the parquet's vertex set equals the interpolated cell's and that the measured
  point count equals the CSV `contact_points` count.
- Memory is bounded (Decision U): a whole-hand block holds over 100 M parquet
  rows. The stage runs the morph as a stream of anchor segments
  (`prepare_contact_morph` -> `ContactMorphRun.segments`), builds, checks and
  writes the table in chunks of about 2 M entries that never split a row
  (`STREAM_CHUNK_ROWS`, `BlockDepthFieldWriter`, which spills to an Arrow IPC
  file in the system temp folder because the metadata's gap counts are known
  only at the end), and aggregation streams both the session parquet (record
  batches) and the session CSV (one block at a time, typed as `pd.concat`
  would). The files are those of a whole-table run.
- `aggregate_session` concatenates the CSVs into
  `<session>_semicontrolled_aggregated_session.csv` and the interpolated parquets
  into `<session>_semicontrolled_aggregated_contact_depth_field_interpolated.parquet`
  (schema `contact_depth_field_interpolated_session` v1, plus `source_block_file`
  and `block_order_id`, `row` kept per block), and copies the forearm PLY.
- `coordinate_space` is `pca_calibrated` in sessions where RF centring passed the
  data through (`no_cluster_found`, 7 of the 11 checked sessions): by design.
- The up-to-date check compares file times only: set `force_processing: true`
  on the task after changing an option or the code.
- `interpolate_depth_field.py` is not used by the stage.
- An up-to-date block whose output CSV lacks the `*_1khz` columns (written
  by a version of the stage before them) raises `RuntimeError` naming
  `force_processing` instead of being skipped.

#### Contact features at 1 kHz

Plan `contact-features-1khz` (linear design of 2026-10-02). The 30 Hz feature
columns `contact_area`, `contact_depth` and `contact_location_x/y/z` hold a
value on the Kinect-frame rows only (~3 % of the 1 kHz rows). The stage adds
one `<name>_1khz` column per feature:

| row | `<name>_1khz` |
|---|---|
| anchor (Kinect-frame row inside the nerve-recorded span) | the 30 Hz cell's **text**, copied (so any CSV parser reads the same value; NaN stays NaN) |
| filled row (`contact_points_is_interpolated == True`) | `(1 − t)·a + t·b`, `a`, `b` the two bracketing anchors' 30 Hz values, `t = step/(n_inner + 1)` the morph's own row fraction (`gap_fractions`), written as `repr(float)` |
| every other row (gaps not filled, outside touches, anchors outside the nerve span) | empty (NaN) |

- **The filled rows are exactly the morph's.** The gap list comes from
  `ContactMorphRun.filled_gaps()`, and the stage asserts that the filled mask
  equals `contact_points_is_interpolated`. The pure fill is
  `linear_feature_interpolation.fill_gaps_linearly` (no file, no column name).
- **Checks before the morph** (a bad input fails in seconds): a missing source
  column raises `KeyError`; a `_1khz` column already present, a value on a
  non-anchor row of a source column, or an unparsable anchor value raises
  `ValueError`. A ±inf anchor value, or a NaN anchor value bracketing a filled
  gap, raises `ValueError`.
  The one exception is `contact_depth_along_normal`: an empty anchor there (a
  contact frame whose lines all have no value) leaves its gaps empty in that
  column, never filled.
- **Zero vs absent:** an anchor without contact keeps its 30 Hz values
  (`contact_area = 0`, `contact_location_* = NaN`); no gap is filled next to it
  (gap rule), so no value is interpolated from a NaN.
- **No geometry is used.** Area and depth between anchors are linear, not what
  the interpolated point sets imply (the parquet holds those). The location
  is a straight chord between two anchor locations and can leave the curved
  forearm. Measured on the 11 sessions (plan Phase 3,
  `docs/development/plans/active/contact-features-1khz/phase3-results.md`):
  distance of filled-row locations to the nearest forearm vertex, median
  ≤ 1.13 mm, p99 ≤ 10.58 mm, max 14.38 mm (ST14-02); no row above 15 mm.
- **Report:** `contact_features_1khz` holds `source_columns`, `columns`, the
  three row rules as text, and `rows`: per column the counts `anchor` (anchor
  with a value), `anchor_nan`, `filled` and `nan` (every NaN row, `anchor_nan`
  included), with `anchor + filled + nan == n_rows`.
- **Aggregation** carries the five columns unchanged in meaning;
  `aggregate_session` re-parses the block CSVs with pandas' default float
  parser and re-writes them, so aggregated values can differ from the block
  text by a few ulp (pre-existing, true of every float column; flagged in the
  Phase 3 results). Read the block CSVs with `float_precision="round_trip"`
  for bitwise values.
- Why linear and not recomputed from the point cloud: the area recomputed
  from the interpolated point sets was ~0.39× the 30 Hz area on anchors
  (Phase 0, `contact-features-1khz/phase0-findings.md`); cubic interpolation
  overshoots (29 mm on locations in an earlier cubic interpolation,
  `bug-rf-explorer-nearest-vertex-distance.md`).

### Review workflow

Besides the pipeline stage, interpolation runs as a separate review workflow
that writes only to its own folder, so Basil can judge the result by eye.

```bash
python code/scripts/contact_interpolation_review.py \
    --dag-config configs/contact_interpolation_review_dag.yaml
```

In the GUI (`python code/scripts/launch_pipeline_gui.py`) it is
**Postprocess → Contact Interpolation [Review]** (`configs/launcher.yaml`).

Two tasks run per session, each guarded by `should_process_task`:

1. `interpolate_contacts`: every block CSV → interpolated CSV + report JSON.
2. `render_review_videos` (depends on 1): one review video and one chapters CSV
   per block, and `review_index.csv` for the session.

### DAG options

Every option is required; the code has no defaults. From
`configs/contact_interpolation_review_dag.yaml`:

| key | shipped value | meaning |
|---|---|---|
| `parameters.kinect_configs` | `[valid_configs_ST13-01, valid_configs_ST16-05]` | sessions, resolved under `configs/kinect_configs/` |
| `parameters.source_stage` | `rf_centered` | `rf_centered` or `pca_calibrated` (see *Source stages*) |
| `interpolate_contacts.options.force_processing` | `false` | re-run even if the outputs are up to date |
| `k_neighbours` | `10` | kNN surface graph |
| `cluster_eps_mm` | `4.0` | single-linkage distance that separates finger patches |
| `min_cluster_size` | `3` | smaller patches are absorbed into their nearest neighbour |
| `contact_mode` | `auto` | `auto`, `single` or `multi`; `auto` decides once per block |
| `precision_decimals` | `1` | decimals of the filled coordinates (anchors are copied verbatim) |
| `max_surface_distance_mm` | `15.0` | every morph endpoint and filled point must lie this close to a vertex |
| `geodesic_cache_sources` | `6000` | single-source geodesic rows kept (LRU); ~1.3 GB at 17 929 vertices; results do not depend on it |
| `touch_scope` | `within_touch` | `within_touch`: fill a gap only between two Kinect frames of the same validated touch (`single_touch_id` > 0), else `touch_boundary`; `any`: ignore the touch labels (the rule before plan Decision 54). Equal in both YAMLs |
| `render_review_videos.options.force_processing` | `false` | as above |
| `include_rgb` | `true` | third panel with the Kinect RGB frame (the primary MP4 must exist) |
| `sample_every_n_rows` | `3` | rows advanced per video frame |
| `playback_fps` | `30` | slow-motion factor = `playback_fps × sample_every_n_rows / 1000` = 0.09× (~11× slower) |
| `camera` | `{mode: auto_pca, overrides: {}}` | camera of the point panels, one per session: `auto_pca` looks straight down onto the forearm skin (least-variance axis of its vertices), long axis horizontal, camera on the contacts' side, contact centroid on the right; `overrides: {<session>: {elev_deg, azim_deg}}` gives a session a fixed elevation/azimuth camera (plan Decision K) |
| `colour_by` | `depth` | `depth`: inferno fill by penetration, patch rings, colour bar; `patch`: fill by finger patch |
| `filename_labels` | `gesture: {tap: tap, stroke: stroke}`, `contact_size: {one finger tip: 1-finger, whole hand: whole-hand}` | slugs for the output names; an unmapped value raises |

The patch colours of the video reuse `cluster_eps_mm` and `min_cluster_size`.

### Source stages

The tool reads three artefacts of **one** postprocessing stage, so the contacts,
the forearm and the depth field share one coordinate space:

| artefact | path under `3_merged/<session>/` |
|---|---|
| block CSV | `blocks_<stage>/<session>_semicontrolled_<block>_merged_data_pca-xyz.csv` |
| depth field | `blocks_<stage>/<session>_semicontrolled_<block>_contact_depth_field_pca-xyz.parquet` |
| forearm | `forearm_<stage>/<session>_forearm.ply` |

`<stage>` is `rf_centered` or `pca_calibrated`. A missing file raises before
anything runs. The PLY's vertex count must equal the parquet's
`reference_ply_vertex_count`. Haonan's example paired raw-space CSVs with the
registered `_unified_registered.ply`, which is a different space; that pairing
is not offered. Sessions with a single forearm (ICP skipped) resolve the same
way, because `fetch_forearm_of_reference` names the forearm
`<session>_forearm.ply` whichever PLY it found.

### Outputs

Everything goes to `3_merged/<session>/contact_interpolation_review/`. No
canonical stage folder is written, and deleting that folder is a complete
rollback.

| file | content |
|---|---|
| `<block-csv-stem>_contact-interpolated.csv` | same row count as the input: `time_nerve`, `frame_index`, `contact_points_interpolated`, `contact_points_is_interpolated`, `contact_depths_interpolated` |
| `<block-csv-stem>_interpolation_report.json` | `session`, `block`, `created`, `runtime_s`, `source_commit` (`e4c2649`), `inputs`, `forearm_vertex_count`, `n_rows`, `n_anchor_rows`, `gap_counts`, `params`, `depth`, `output_csv` |
| `videos/<block>_<gesture>_<contact size>_review.mp4` | one whole-block review video, e.g. `block-order-01_tap_1-finger_review.mp4` |
| `videos/<block>_<gesture>_<contact size>_chapters.csv` | one row per touch: `single_touch_id`, `trial`, `gesture`, `contact_size`, `speed_cm_s`, `force`, `video_start`, `video_end` (`mm:ss.s`), `n_anchors` |
| `review_index.csv` | one row per block video: `session`, `block`, `gesture`, `contact_size`, `video_path`, `video_duration`, and the empty `verdict` and `notes` for the reviewer |

The interpolated columns:

- `contact_points_interpolated`: on anchor rows, the input cell byte for byte;
  on filled rows, the morphed contacts rounded to `precision_decimals`; on every
  other row, NaN.
- `contact_points_is_interpolated`: `True` only on filled rows.
- `contact_depths_interpolated`: `[d1 d2 ...]`, the signed depth (mm, negative
  is penetrating) of each point of `contact_points_interpolated`, in the same
  order, at full float64 precision. Anchor rows carry the measured depths from
  the parquet; filled rows carry the depths blended along each morph path.

`gap_counts` in the report holds `interpolated`, `onset`, `offset`,
`frame_skip`, `no_contact`, `touch_boundary`, `rows_interpolated`, `empty_share_single_vertex`,
`no_nerve_time_rows` and `no_nerve_time_anchors` (see the rules below).

The review video shows three panels side by side: the held original (the last
measured Kinect frame), the interpolated contacts and the Kinect RGB frame.
Each frame has a header with the time, the Kinect frame index, the current
touch (id, trial, speed, force) or "no touch", and a MEASURED / INTERPOLATED /
NOT FILLED badge. The video runs from the block's first to its last anchor;
use the chapters CSV to jump to a touch. The render refuses to overwrite a
`review_index.csv` that holds a verdict or a note.

A block must hold exactly one gesture and one contact size over its touches.
A touch with more than one value (or none) of gesture, contact size, speed,
force or trial raises.

### Rules adapted from Haonan's version

- **Anchors are Kinect frames.** An anchor is a row whose `frame_index` is not
  null. Anchor rows are copied through verbatim (not re-rounded) and never
  modified. Nothing is extrapolated before the first or after the last anchor.
- **Gap rule by frame index, not row count.** A gap is filled only when its two
  anchors have consecutive `frame_index` values (difference exactly 1) and both
  hold at least one contact. This replaces `--max-gap 33`, which failed on the
  33-or-34-row spacing. Every other gap stays empty and is counted by reason:
  `onset` (the earlier anchor is empty), `offset` (the later one is empty),
  `frame_skip` (a Kinect frame is missing) or `no_contact` (both are empty).
- **Within one validated touch** (plan Decision 54, `touch_scope: within_touch`).
  A gap that passes the rule above is filled only if both anchors carry the
  same `single_touch_id` > 0; otherwise (two touches, touch and no touch, or no
  touch on either side) it stays empty and is counted as `touch_boundary`.
  Every Kinect-frame row must carry an integer `single_touch_id` >= 0, or the
  run raises. The standalone `interpolate_depth_field.py` reads no touch
  labels and applies no touch scope.
- **15 mm on-surface check.** Every morph endpoint and every filled point, as
  written, must lie within `max_surface_distance_mm` (15 mm) of a forearm
  vertex, or the run raises.
- **Empty-share single-vertex exception.** When two finger patches merge (or
  one splits), the shared patch is divided on a geodesic nearest-cluster
  boundary. If a claimant's share is empty, it gets the single geodesically
  nearest vertex (Haonan's rule). This is a documented exception to the
  fail-fast rule (Decision A of the plan): it happens in ~29 % of the
  whole-hand gaps of ST13-01 block 02. It is counted per gap as
  `empty_share_single_vertex`, a subset of `interpolated`. The alternative,
  leaving such gaps unfilled, is kept in
  `docs/development/plans/ideas/empty-share-leave-unfilled.md`.
- **Nerve-recorded span.** Only the rows from the block's first to its last
  row with a `time_nerve` are used. Rows without a nerve time may form a head
  or a tail of the block (the Kinect recording can start earlier or run
  longer). Their anchors are left out before the gap rule, so no gap is formed
  into them, and they are counted as `no_nerve_time_rows` /
  `no_nerve_time_anchors`. A row without a nerve time between two timed rows
  raises. ST13-01 block 04 (799 tail rows) and ST16-05 block 10 (553) have
  such a tail. A **zero head** counts as no nerve time too (Decision P): a
  leading run of at least two rows with `time_nerve == 0.0` exactly, followed
  by strictly increasing positive times (ST14-02 block 01: 360 rows; ST14-04
  block 01: 4 840 rows). A zero run anywhere else raises; a single leading
  `0.0` is an ordinary first sample.
- **Depth: deepest wins.** Depths are joined to each anchor's contact points
  by order (count and `vertex_id` asserted), blended linearly along each path
  (`(1 - t) * d_source + t * d_target`), and asserted to lie within the two
  anchors' range. Where several points or paths land on one vertex, the
  deepest (minimum signed depth) is kept, whatever the order. This is the
  depth-field viewers' convention.
- **Fail fast.** Haonan's silent fallbacks now raise: a non-string or
  malformed cell, an unreachable geodesic, a non-finite matching cost, a
  missing time column. The one other degenerate case kept by design is in
  `cluster_points` (every cluster below `min_cluster_size` → one patch).
- **Geodesics on demand.** The all-pairs matrices (~4 GB for the 17 929-vertex
  ST16-05 forearm) are replaced by single-source Dijkstra rows in a bounded
  LRU cache. The values are identical.

### Standalone CLIs

Both of Haonan's tools remain as thin CLIs, with required paths and no default
data location. Run them from the repository root after `pip install -e .`:

```bash
# contact points (+ their depth), one CSV per block
python -m postprocessing.contact_interpolation.interpolate_contact_points \
    --ply <forearm.ply> --contacts <block_merged_data_pca-xyz.csv> ... \
    --depth-fields <block_contact_depth_field_pca-xyz.parquet> ... --outdir <dir>

# depth field, one <parquet-stem>_interpolated.parquet per block
python -m postprocessing.contact_interpolation.interpolate_depth_field \
    --ply <forearm.ply> --fields <block_contact_depth_field_pca-xyz.parquet> ... \
    --merged <block_merged_data_pca-xyz.csv> ... --outdir <dir>
```

The depth-field tool pairs `--fields` and `--merged` by order and raises if
their block tags differ. Its optional arguments are `-k`,
`--geodesic-cache-sources`, `--contact-mode`, `--cluster-eps`,
`--min-cluster-size`, `--max-surface-distance-mm` and `--aggregate` (`min` =
deepest, the default; `mean`; `max`). It requires the input's
`units == "mm"`, `sign_convention == "negative_is_penetrating"`, a known schema
version and a matching vertex count. Its output schema is
`contact_depth_field_interpolated` v1, long form, with `row`, `time_nerve`,
`x`, `y`, `z`, `signed_depth_mm`, `vertex_id` and `is_measured`. It carries the
input's metadata forward, with the parameters, the gap counts and the source
commit.

### Known limitations

- **Whole-hand vertex sets differ between the two tools on ~3 % of rows.** The
  depth-field tool clusters unique vertex ids after aggregation; the contact
  tool clusters the raw CSV points (with duplicates and ≤ 0.1 mm offsets). On
  ST13-01 block 02 (whole hand) the vertex sets differ on 1670 of 56 361 filled
  rows (2.96 %, median Jaccard 0.944). Single-finger blocks agree exactly
  (block 01: 28 515 of 28 515 rows). This is documented, not fixed; see
  `docs/development/plans/ideas/harden-depth-field-interpolation.md`.
- **Stale `coordinate_space` label.** The ST13-01 `blocks_rf_centered`
  parquets declare `coordinate_space: pca_calibrated`, yet their points pass
  the 15 mm check against the `forearm_rf_centered` vertices their ids name.
  The label looks stale upstream. The depth-field tool carries it forward
  unchanged. Not investigated.
- **Large files.** The depth column is written at full precision so the anchor
  depths survive bit for bit, which roughly doubles the interpolated CSV
  (ST13-01 block 01: 50 MB → 96 MB). A whole-block video lasts ~19 min and
  takes ~660 MB (mp4v).

## Stored contact group IDs are not this stage's labels

`label_contact_groups` stores `cluster_points` labels of the *preprocessing* cells
(`docs/development/knowledge-base/note-somatosensory-units-and-calculations.md`).
This stage clusters other points, after deduplication and snapping, and keeps its
labels in memory only, so the two can differ.
