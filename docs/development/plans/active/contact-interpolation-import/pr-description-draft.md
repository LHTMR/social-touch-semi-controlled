## Summary

This branch imports Haonan's geodesic contact-point interpolation into `code/src/postprocessing/contact_interpolation/`, with his history. The code is adapted to the repo's fail-fast rules. It becomes a canonical postprocessing stage, `interpolate_contacts_on_forearm`, placed between `center_on_receptive_field` and `aggregate_session`. A review workflow renders side-by-side videos (held original | interpolated | Kinect RGB) so the result can be judged by eye. All 11 checked sessions (99 blocks) were recomputed and verified with the final rule, which fills gaps only within a validated touch.

## Motivation

Kinect runs at 30 Hz and the merged CSVs at the 1 kHz neural rate, so about 33 rows follow each Kinect anchor with no contact data. Analysis forward-filled those rows, which turned every touch into a staircase. Haonan's tool fills each gap along geodesic paths on the forearm surface. His branch could not be merged as it was:
- It was an orphan branch.
- It committed about 55 MB of data.
- Its commits carried AI co-author trailers.
- It had about 15 silent fallbacks.
- It was not wired into the DAG.
- Its example paired raw-space CSVs with a registered-space PLY.

## History import and authorship

- **12 of Haonan's 15 commits were imported with his authorship** (`qsm9za <qsm9za@virginia.edu>`, original author dates) through merge `2c40be8` (`--no-ff --allow-unrelated-histories`). The other 3 became empty after path filtering and were pruned.
- The rewrite used `git filter-repo`, run in a throwaway clone with no remote. It kept only the algorithm files and his README, moved under `contact_interpolation/`. It removed every data file (`data/`, `plot/`, PLY/OBJ/CSV/PNG) and every AI co-author trailer. Checks: `git log origin/dev..HEAD --format=%B | grep -ci co-authored-by` returns `0`, and the plan's blob check found no file over 1 MB and no data file.
- **Haonan's branch is unchanged.** `origin/dev-haonan-interpolate-contact-point` is still at `e4c2649…`, and no `dev-haonan-*` ref was pushed to. The baseline of `git ls-remote` is recorded in the changelog.
- **Documented authorship exception.** Those 12 commits are the only exception to the sole-authorship rule, by Basil's decision. The merge and all 19 later commits are Basil's. `CLAUDE.md` is gitignored, so the tracked record of the exception is `docs/changelogs/contact-interpolation-import.md` plus the message of merge `2c40be8`. The recipe is in `docs/development/knowledge-base/note-importing-collaborator-history.md`.

## Phase commits (Basil)

| Phase | Commits |
|---|---|
| 1 — history import | `2c40be8` merge, `1e0cc52` docs |
| 2 — fail-fast adaptation | `b82c2c6` |
| 3 — review harness | `3d4fa27` whole-block harness, `b8e4e0e` per-session camera (Decision K) |
| 3b — harden depth-field tool | `adcae32` |
| 3c — depth colouring / labels / nerve span | `9a8024a`, `b6f6829`, `a5c071d` |
| 4 — tests and docs | `d833338` |
| 5 — pipeline stage | `a527a75` |
| 6 — recompute and follow-ups | `010dac6` RF passthrough mtime fix (T), `3876e32` memory-bounded streaming (U), `2d233b8` review from stage outputs, `4da4ab6` max-speed videos, `609b3b4` + `c252e5c` two-finger label, `60ad557` trail colour, `23f4382` within-touch rule (Decision 54), `1c3f6dc` final recompute record |

The "Commits" tab reviews the branch one phase at a time. The 12 imported commits (`711dd39` … `33be3a9`) are Haonan's originals; review them as provenance, not as a diff to approve.

## What changed

### New postprocessing stage `interpolate_contacts_on_forearm`
- Inputs: `blocks_rf_centered/` CSV + measured depth-field sidecar, and `forearm_rf_centered/<sid>_forearm.ply`. Output folder: **`3_merged/<session>/blocks_contact_interpolated/`**, 4 files per block:
  - `<block>_merged_data_pca-xyz.csv`: the input CSV byte for byte, plus two appended columns. **`contact_points_is_interpolated`** (bool) marks filled rows. **`in_valid_touch`** (int) is 0 outside a validated touch and the touch id otherwise, carried forward from each anchor onto the 1 kHz rows. `contact_points` is never overwritten.
  - `<block>_contact_depth_field_pca-xyz.parquet`: a byte copy of the measured sidecar.
  - `<block>_contact_depth_field_interpolated_pca-xyz.parquet`: **block schema `contact_depth_field_interpolated` v3** (`row`, `time_nerve`, `x/y/z`, `signed_depth_mm`, `vertex_id`, `is_measured`, `touch_id`). Measured rows are the sidecar's rows verbatim. Filled rows are unique `(row, vertex)` entries with a blended depth. The parquet is built from the same morph table as the CSV flag, so the two agree by construction, and this is asserted per row.
  - `<block>_..._interpolation_report.json`: gap counts by reason, parameters, `source_commit=e4c2649`, `n_rows_in_valid_touch`.
- **`aggregate_session`** (`code/scripts/_4_merging/aggregate_blocks_session.py`):
  - It reads the new stage. The aggregated CSV carries both new columns.
  - It also writes `<sid>_semicontrolled_aggregated_contact_depth_field_interpolated.parquet`, **session schema v2**, with `block_order_id`, `source_block_file` and per-block gap counts in its metadata.
  - It keeps the PLY copy. The parquets and the PLY are now part of its up-to-date check.
  - Its four silent paths now raise: an empty list, an unreadable block, a name without `block-order-NN`, a missing PLY.
- **Readers accept only the current schemas.** A block v2 or session v1 file raises with a message to recompute.
- **Workflow** (`postprocess_workflow_kinect_auto.py` + DAG YAML):
  - The new task sits between RF centring and aggregation, and the Python stage list matches the YAML order (tested).
  - An empty-list guard now raises instead of `continue`, so a skipped stage is never marked completed.
  - A failed session no longer stops the batch: the other sessions run, then the workflow logs a summary and exits non-zero.
- **`center_on_receptive_field` passthrough** uses `shutil.copyfile` instead of `copy2` (Decision T). Before, 7 of 11 sessions looked stale on every run. The stage's own byte copies use `copyfile` for the same reason.

### Interpolation rule
- **Gap rule:** a gap is filled only between two anchors whose Kinect frame indices differ by exactly 1 and that both hold contacts. This replaces Haonan's `--max-gap 33` row count, which fails on 33- or 34-row gaps.
- **Within-touch rule (Decision 54, shipped `touch_scope: within_touch`):** both anchors must also carry the same `single_touch_id > 0`. Every other gap stays empty and is counted:
  - `onset`, `offset`, `frame_skip` and `no_contact`, as before;
  - `touch_boundary`, which is new.

  `touch_scope: any` reproduces the earlier rule exactly. With `within_touch`, the stage asserts that no interpolated row has `in_valid_touch == 0`. A missing, non-integer or negative label on any anchor row raises.
- **Fail-fast:** Haonan's silent fallbacks now raise, with one exception, Decision A. An empty nearest-cluster share gets the single nearest vertex. This is documented at the call site and counted as `empty_share_single_vertex`.
- **Other rules:**
  - A ≤ 15 mm on-surface post-condition.
  - The PLY vertex count is checked against the parquet's.
  - Nothing is extrapolated past an anchor.
  - Rows without a nerve time are counted and never interpolated: a NaN head or tail, or a leading run of `time_nerve == 0.0` (Decisions J/P). A NaN hole inside the span raises.
- **Geodesics** use on-demand single-source Dijkstra with a bounded LRU cache instead of all-pairs matrices, which would take ~4 GB at 17 929 vertices (Decision C). The values are identical to all-pairs (tested).

### Memory-bounded streaming (Decision U)
The first Phase 6 run was killed for low memory on ST16-05 block 12, which has ~150 M parquet rows. The stage had held the whole block table in memory several times over, at ~380–480 B per row.
- The morph now streams one anchor + gap at a time, in chunks of about 2 M entries that never split a CSV row. Every check runs per chunk, and exactly-once sidecar and flag accounting runs across chunks.
- `BlockDepthFieldWriter` spills to a temporary LZ4 Arrow IPC file and transcodes it to parquet at close. The gap counts are only known at the end, and pyarrow fixes schema metadata when the writer opens.
- `aggregate_session` streams the session parquet in record batches and writes the session CSV one block at a time, with dtypes equal to `pd.concat`'s.
- **Outputs are unchanged:** three real blocks re-ran byte-identical, and the ST14-04 aggregation and the ST16-05 streamed CSV are identical to before.
- Peak RSS for the final recompute was 3.47 GB.

### Review harness and max-speed videos
- `code/scripts/contact_interpolation_review.py` + `configs/contact_interpolation_review_dag.yaml`, registered in `configs/launcher.yaml` under Postprocess. The renderer extends Haonan's OpenCV projection renderer (`review_video.py`, renamed from his `interpolate_video.py` with `git mv`).
- Panels: the held original, the interpolated contacts and the Kinect RGB frame. Contacts are filled with inferno by penetration depth on a fixed per-block range. Finger patches are drawn as rings, and the forearm in its PLY colours. Each session gets an automatic PCA camera (Decision K).
- Each block gets a whole-block video with a chapters CSV, and each session gets a `review_index.csv` with `verdict`/`notes` columns for Basil. The run refuses to overwrite an index that holds a verdict.
- `source: pipeline_stage` renders exactly what the stage wrote. It first cross-checks the stage outputs against the stage report, then streams the parquet one row group at a time. `source: review_interpolation` keeps the harness's own interpolation.
- **Max-speed videos**, with `touch_filter: {speed: session_max}`:
  - Each block's video holds only the touches at the session's highest speed, back to back, with separator cards between them.
  - Files carry a `max<speed>cms` tag, and the index is `review_index_max_speed.csv`.
  - Blocks with no touch at that speed get an index row with a `skip_reason`.
  - `speed: all` renders frame-identically to the code before this change.

### Tests
- `code/tests/test_contact_interpolation.py`: the algorithm, rules, harness and renderer, on synthetic fixtures.
- `code/tests/test_postprocess_contact_interpolation_stage.py`: the stage, schemas, aggregation, workflow guards, streaming identity and stage order.

## Recompute results (Phase 6, `within_touch`, at `23f4382`)

All 11 sessions and 99 blocks passed `verify_final.py` with 0 failures. Every stage up to and including `center_on_receptive_field` logged as up to date; only the new stage and `aggregate_session` ran. The run took 3 h 30 min of wall time. All files are block parquet v3 and session parquet v2; no older version remains.

| Session | blocks | rows | rows interpolated | gaps filled | touch_boundary | onset / offset / frame_skip / no_contact | empty_share_single_vertex | no_nerve_time rows / anchors | interp. parquet rows | block parquet GB | session parquet GB | runtime |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ST13-01 | 4 | 354 865 | 162 496 | 5 026 | 1 348 | 352 / 353 / 0 / 3 540 | 531 | 799 / 23 | 21 089 388 | 0.21 | 0.21 | 3.2 min |
| ST13-02 | 8 | 455 764 | 221 383 | 6 847 | 363 | 152 / 151 / 0 / 6 050 | 216 | 3 477 / 102 | 40 753 246 | 0.37 | 0.37 | 4.6 min |
| ST13-03 | 10 | 642 596 | 257 963 | 7 978 | 1 254 | 283 / 280 / 0 / 9 359 | 479 | 3 916 / 114 | 62 813 102 | 0.57 | 0.58 | 7.9 min |
| ST14-01 | 9 | 495 297 | 200 368 | 6 197 | 1 348 | 224 / 221 / 0 / 6 688 | 286 | 5 804 / 172 | 63 274 856 | 0.57 | 0.57 | 11.5 min |
| ST14-02 | 6 | 495 666 | 216 796 | 6 705 | 3 106 | 327 / 321 / 0 / 4 326 | 605 | 2 662 / 79 | 67 000 784 | 0.63 | 0.64 | 22.6 min |
| ST14-04 | 3 | 157 633 | 53 837 | 1 665 | 509 | 115 / 115 / 0 / 2 076 | 82 | 8 249 / 246 | 11 451 882 | 0.11 | 0.11 | 1.6 min |
| ST16-02 | 15 | 950 896 | 421 299 | 13 030 | 1 495 | 329 / 326 / 0 / 13 118 | 614 | 7 285 / 214 | 230 834 279 | 2.12 | 2.14 | 35.2 min |
| ST16-03 | 5 | 276 498 | 126 844 | 3 923 | 113 | 61 / 61 / 0 / 4 089 | 124 | 1 458 / 43 | 35 514 188 | 0.32 | 0.32 | 4.0 min |
| ST16-05 | 16 | 1 296 462 | 552 321 | 17 082 | 5 701 | 941 / 930 / 0 / 14 207 | 1 905 | 553 / 16 | 341 003 005 | 3.31 | 3.32 | 77.1 min |
| ST18-01 | 16 | 1 267 962 | 553 406 | 17 116 | 7 111 | 762 / 751 / 0 / 12 225 | 1 893 | 1 963 / 58 | 123 770 186 | 1.08 | 1.08 | 25.5 min |
| ST18-04 | 7 | 404 698 | 152 393 | 4 713 | 624 | 118 / 116 / 0 / 6 495 | 194 | 2 311 / 68 | 49 638 435 | 0.45 | 0.46 | 5.9 min |
| **Total (11)** | **99** | **6 798 337** | **2 919 106** | **90 282** | **22 972** | **3 664 / 3 625 / 0 / 82 173** | **6 929** | **38 477 / 1 135** | **1 047 143 351** | **9.75** | **9.79** | **3.32 h** |

**Compared with the touch-agnostic run:**
- Rows interpolated fell from 3 661 877 to 2 919 106 (−20.3 %; −2.8 % in ST16-03, −31.7 % in ST14-02).
- Gaps filled fell from 113 254 to 90 282.
- Block parquets shrank from 13.76 to 9.75 GB.
- In every session, the earlier filled count equals filled + `touch_boundary`, so no gap is filled now that was not filled before.
- The other gap reasons (onset, offset, frame_skip, no_contact) and the `no_nerve_time_*` counts are unchanged.

**Max-speed review set** (from the final outputs): 11 sessions, 99 blocks, **26 videos** (73 blocks skipped, `skip_reason` "no touch at session max speed"), 2 118 touches, 79.0 min, 2.01 GB. The session max speed is 24 cm/s in 6 sessions, 18 cm/s in 4 and 9 cm/s in ST16-03. The 84 earlier full-block review files were left unchanged.

## Out of scope

- Adding the new stage to the postprocessing viewers' stage lists (Decision Q).
- Comparing against, or replacing, any downstream cubic `limit_area='inside'` 1 kHz interpolation (downstream analyses are out of scope of this repository).
- A shaded-mesh PyVista renderer. Haonan's OpenCV projection renderer is extended instead.
- Haonan's other scripts. `interpolate_test.py`, `inspect_rf_centered.py` and `plot_contact_depth_field.py` are not imported; the last one was "as received" from a third party and is not his work.

## Verification

Success Criteria, with their state in the plan:

- [ ] Haonan's ref unchanged before/after (`e4c2649…`, `ls-remote 'dev-haonan-*'` identical). *Checked in the changelog, but the plan's box is not ticked.*
- [ ] `git log` / `git blame` credit Haonan for the imported commits
- [ ] `co-authored-by` count on the branch is `0`. *Re-checked while composing this PR: `0`.*
- [ ] No data file or blob over 1 MB newly reachable
- [ ] Workflow writes one review video + chapters per block for ST13-01 (4) and ST16-05 (16)
- [ ] Chapters CSV has one row per touch with the listed columns
- [ ] A touch with more than one (or no) value of a label raises
- [ ] `review_index.csv` columns, and refuses to overwrite verdicts
- [x] Max-speed review videos (Decisions 42–46)
- [ ] Video/chapters names carry gesture and contact size (Decision I)
- [ ] Per-frame header (time, frame index, touch, MEASURED/INTERPOLATED/NOT FILLED), slow-motion factor from YAML
- [x] Depth colouring
- [x] Depth through the morph
- [x] Forearm colours
- [ ] Anchor rows match the input `contact_points` byte for byte
- [ ] Every interpolated point ≤ 15 mm from a forearm vertex (asserted in code)
- [ ] `pytest` passes, including the new tests
- [ ] `grep -rn "from analysis\|import analysis" code/` returns zero hits
- [x] Stage order (Phase 5)
- [x] Stage CSV identical to the input plus the flag column
- [x] Sidecar byte copy
- [x] Interpolated depth field v2 reads back and matches the harness *(the criterion text predates Decision 54; v3 is shipped)*
- [x] Review outputs unchanged by the refactor
- [x] aggregate_session
- [x] Workflow guard
- [x] Phase 6: 11 sessions recomputed and verified

**Tests:** `pytest` was **not run in this session**. The latest suite result recorded in a commit message is `1017 passed, 7 skipped` at `23f4382`. `1c3f6dc` changes only documentation.

## Review order

Code only. The 9 files of documentation and plans are excluded (see the end of this section).

**1 · Contracts — start here (6 files)**
- `code/src/postprocessing/contact_interpolation/interpolated_depth_field_io.py`: block v3 / session v2 schemas, the dtypes (`touch_id` int32), the carried metadata, and whether the readers really refuse block v2 / session v1. Also check the `BlockDepthFieldWriter` spill-and-transcode: the row-group layout, and `row` sorted across chunks.
- `code/src/postprocessing/contact_interpolation/interpolation_params.py`: the exact key set and types of the eight options, including `touch_scope`, with no defaults.
- `configs/postprocess_workflow_kinect_auto_dag.yaml`: task order, `depends_on` chain and interpolation option values. They must equal the review YAML's; a test enforces this.
- `configs/contact_interpolation_review_dag.yaml`: `source`, `touch_filter`, `separator_frames`, `filename_labels` (including `two finger pads`), and `touch_scope: within_touch`.
- `code/src/postprocessing/depth_field_stage_io.py`: the CSV → interpolated-parquet name mapping that the stage, aggregation and review all rely on.
- `code/src/postprocessing/contact_interpolation/__init__.py`: the public API surface.

**2 · Core logic (12 files)**
- `code/src/postprocessing/contact_interpolation/interpolation_rules.py`: the frame-index gap rule, `apply_touch_scope` (does `touch_boundary` catch touch↔no-touch and no-touch↔no-touch?), `touch_id_per_row` (0 before the first anchor, carried value in the NaN tail), and `nerve_recorded_span` (the zero head needs ≥ 2 zeros; an inner hole raises).
- `code/src/postprocessing/contact_interpolation/pipeline_stage.py`: the text-level append of the two columns (the rest of the CSV must stay byte-identical), the per-chunk CSV↔parquet assertions, exactly-once sidecar consumption, and no row flagged in two chunks.
- `code/src/postprocessing/contact_interpolation/interpolate_contact_points.py`: `prepare_contact_morph` / `ContactMorphRun.segments()` streaming. Check that anchors pass through verbatim, that nothing is extrapolated past an anchor, and that depths are aligned to `vertex_id` by order.
- `code/src/postprocessing/contact_interpolation/surface_morph.py`: the replaced fallbacks, the one kept exception (the `nearest_share` single nearest vertex, which must be counted), and the LRU Dijkstra cache bound.
- `code/scripts/_4_merging/aggregate_blocks_session.py`: the two-pass streamed CSV. Its dtypes must equal `pd.concat`'s for all-NA and empty columns. Also check the batched session parquet, the four new raises and the extended up-to-date check.
- `code/scripts/_5_postprocessing/center_on_receptive_field.py`: `copy2` → `copyfile`. The mtime must no longer predate the input PLY.
- `code/src/postprocessing/contact_interpolation/review_stage_source.py`: `check_stage_block` cross-checks against the report, the `touch_id` vs `in_valid_touch` check, and row-group carry-over at group boundaries.
- `code/src/postprocessing/contact_interpolation/review_touch_filter.py`: the `session_max_speed` computation, segment cuts, and separator frames counted in chapter times.
- +4 more: `review_touches.py`, `review_video.py`, `review_camera.py`, `interpolate_depth_field.py` (standalone, not used by the pipeline).

**3 · Wiring (6 files)**
- `code/scripts/postprocess_workflow_kinect_auto.py`: the stage list order must equal the DAG, the empty-list guard must raise inside the executor, and the batch must continue past a failed session and then exit non-zero.
- `code/scripts/_5_postprocessing/interpolate_contacts_on_forearm.py`: option validation via `InterpolationParams.from_options`, per-block `should_process_task` / `clean_task_outputs` over all 4 outputs, and the lazy surface build.
- `code/scripts/_5_postprocessing/__init__.py`: the export of the new stage (it rebinds the module name to the function).
- `code/scripts/contact_interpolation_review.py`: the `pipeline_stage` mode must refuse `interpolate_contacts` being enabled; each session's camera must be computed once and passed to every block.
- `code/src/postprocessing/contact_interpolation/review_tasks.py`: file-level tasks; `InterpolationParams` must still be importable here.
- `configs/launcher.yaml`: the Postprocess entry for the review workflow.

**4 · Tests (2 files)**
- `code/tests/test_postprocess_contact_interpolation_stage.py`: pins the stage CSV identity, schema round trips, old-version refusal, streaming = whole-table output, aggregation raises, workflow guards and stage order.
- `code/tests/test_contact_interpolation.py`: pins the gap reasons, `within_touch` vs `any`, fail-fast raises, the review CSV SHA-256 against the pre-refactor code, and frame identity across review sources.

If you read only one file, read `code/src/postprocessing/contact_interpolation/pipeline_stage.py`. It is where the canonical output is produced, and every guarantee about unchanged `contact_points`, flag = filled rows and CSV↔parquet consistency is asserted there.

Not part of the code review: 9 documentation and plan files:
- the module `README.md`
- the changelog
- the knowledge-base note and its README entry
- the plan
- 4 idea notes

## Decisions taken without Basil

Basil gave standing authorisation on 2026-09-23. The orchestrator logged 57 decisions (plus the lettered decisions K, T and U in the plan). Grouped:

- **Pipeline-stage design (11, 12, 17–22, 24, 25, 27–30):**
  - Extend this plan and branch rather than open a new one.
  - Research the design before implementing.
  - Stage name `interpolate_contacts_on_forearm` and folder `blocks_contact_interpolated/`.
  - The CSV only gains the flag column; geometry and depth go to the parquet, built from the contact morph (option (b)).
  - `aggregate_session` writes the CSV + the session parquet + the PLY copy.
  - Silent paths in aggregation and the workflow become raises.
  - Viewers deferred to an idea note.
  - The `coordinate_space` passthrough label is correct by design.
  - `copyfile` instead of `copy2` everywhere a byte copy decides up-to-dateness.
  - A zero-time head needs at least two `0.0` rows.
  - A read-only preflight blocks any session where a stage upstream of RF centring would re-run.
- **Valid-touch restriction (54–57):**
  - Fill only within one validated touch; add `touch_boundary` and `in_valid_touch`; keep every row.
  - Recompute all 11 sessions; redo the max-speed videos afterwards.
  - Kill the superseded touch-agnostic render.
- **Memory (37, Decision U):** make the stage and aggregation memory-bounded and prove identical output, rather than disable the low-memory safeguard.
- **Review camera and presentation (7, 13, 14, 16, 33–35, 52):**
  - Automatic PCA camera per session with no override, and both sessions re-rendered.
  - ST16-05's 180° rotation relative to RGB accepted.
  - The fixed per-block colour range kept.
  - The trail recoloured to a pale tint and grey dropped from the ring palette, with the `-0.00` and "INTERPOLATED (interpolated)" cosmetics fixed at the same time.
- **Review from stage outputs and max-speed set (39–46, 49–51, 53):**
  - Render from the pipeline outputs (`source: pipeline_stage`).
  - Pre-check the RGB MP4s (all present).
  - Max speed is per session, computed from the data.
  - Videos hold only the max-speed touches, back to back; blocks without one are skipped with a reason.
  - Tagged names, so nothing collides; all 11 sessions included.
  - `two finger pads: 2-finger` added to the committed YAML.
  - Grey points investigated before the PR (a display issue; the stage data is clean).
- **Run operations and data hygiene (1, 2, 4–6, 8, 10, 26, 32, 40, 47, 48):**
  - Forced re-interpolation via scratch YAML copies; committed YAMLs untouched.
  - Stale or old-name videos re-rendered or deleted once the new ones verified.
  - Partial files moved to the scratchpad.
  - Overlapping runs where the outputs were disjoint.
  - The full-block render left partial (9 of 60 blocks) once max-speed videos became the deliverable.
- **Scope and follow-ups (3, 9, 36):**
  - Tests and docs written in parallel with the long run.
  - The emoji/cp1252 crash worked around with `PYTHONIOENCODING=utf-8`, not fixed.
  - ST16-05's low touch counts per block flagged as an upstream segmentation matter.
- **Incident (31):** the first "read-only" preflight re-ran `center_on_receptive_field` for the 7 passthrough sessions. The rewritten files (60 CSVs, 60 sidecars, 7 PLYs, 7 `rf_center_origin.json`) were verified byte-identical to their sources; only the mtimes changed.

### Open questions for Basil

1. **(18)** Do downstream consumers need the interpolated points in the CSV? If yes, switch to option (c): a points column in the CSV, without depths.
2. **(49)** Did "max speed" mean 24 cm/s only? Four sessions peak at 18 or 9 cm/s. Switching is a one-line YAML change (~1 h render).
3. **(54)** Should two adjacent touches with continuous contact be bridged? This is one config switch.
4. **(33)** Should the depth colour range be clipped at the 99th percentile? ST16-05 whole-hand blocks reach 20–25 mm, so most contacts render dark.
5. **(38)** `frame_skip` is 0 in every block of every session. Can you confirm that dropped Kinect frames are not expected in these recordings?
6. **(14)** Should the point panels match the RGB panel's orientation? ST16-05 is rotated 180° relative to it. `rf_centered` space has no Kinect pose to match against.

Also flagged for a look, with no decision needed: the ST16-05 reference "forearm" PLY is a hand (dorsum + fingers) (15), and ST16-05 blocks 05–08 and 13–16 hold only 11–13 touches each (36).

## Review notes

- **Docs that lag the code.** Parts of the changelog `docs/changelogs/contact-interpolation-import.md` predate Phase 5:
  - Its intro and "Known limitations" still say the interpolation is "not in the canonical pipeline" and runs "only as a review workflow".
  - Its decision table stops at J.
  - Its "stale `coordinate_space`" item was corrected by Decision R.

  In the plan, In Scope item 9 says "parquet v2" while v3 is shipped, Phase 4's boxes are unticked although `d833338` delivered tests and docs, and Phase 3's header still reads "3.6 paused". The code and the Phase 6 section are the current truth.
- **Authorship record.** The plan's In Scope item 3 puts the exception in `CLAUDE.md`, but that file is gitignored, so the exception is not in this diff. The tracked record is the changelog + merge `2c40be8`.
- **Upstream neural filter caveat.** "Neural-valid" rows here mean only that the merging step's `filter_by_neural_quality` removed the trials marked `Not2Use` in the quality-check xlsx. No other neural-quality criterion is applied upstream. `in_valid_touch` adds touch validity on top of that.
- **Known follow-ups (not in this PR):**
  - Idea notes in `docs/development/plans/ideas/`:
    - `viewer-contact-interpolated-stage.md`: add the stage to the postprocessing viewers' stage lists (Decision Q).
    - `empty-share-leave-unfilled.md`: leave empty-share gaps unfilled instead of using the single-vertex rule.
    - `harden-depth-field-interpolation.md`: the ~3 % whole-hand vertex-set discrepancy between the two tools.
    - `fail-fast-single-touch-metadata.md`: `find_single_touches.py` silently defaults `tap`/`normal`.
  - Colour-range clipping (open question 4).
  - The pre-existing emoji/cp1252 crash at import in `point_cloud_visualizer.py` when stdout is not UTF-8. Runs used `PYTHONIOENCODING=utf-8`; it is not fixed here.
  - The batch runner's `Failed to load config` path still logs and drops a config silently (outside Decision O).
- **Data on disk.** The stage outputs of the 11 sessions live under the data root, not in git. The block and session parquets alone are 19.5 GB (9.75 + 9.79), plus the CSV and sidecar copies. See the plan's Rollback Plan for how to undo them.
- **Collaborator note not in this PR.** `docs/for-collaborators/contact-interpolation-outputs.md` (with `contact-depth-field-parquet.md` and `examples/`) is intentionally untracked. It describes these outputs for downstream users and is shared separately.

---

Plan: `docs/development/plans/active/contact-interpolation-import.md`
Commits: 32 (12 Haonan + 19 Basil + 1 merge) · Files changed: 35 (+14 069 / −117)

🤖 Generated with [Claude Code](https://claude.com/claude-code)
