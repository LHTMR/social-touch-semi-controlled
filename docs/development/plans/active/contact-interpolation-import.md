# Plan: Contact-Point Interpolation Import (Haonan) + Side-by-Side Review Harness

**Date:** 2026-09-23
**Author:** Basil Duvernoy (algorithm by Haonan, `qsm9za@virginia.edu`)
**Status:** In Progress (awaiting review)
**Base Branch:** `dev`
**Branch:** `feature/contact-interpolation`

---

## Overview

Haonan's work lives on the branch `origin/dev-haonan-interpolate-contact-point` (15 commits, tip `e4c2649`). This plan brings his geodesic contact-point interpolation into `code/src/postprocessing/contact_interpolation/`. His commits are imported as his own, so `git blame` and `git log` still credit him. The data files and the AI co-author trailers are removed, and his branch on origin is left untouched. After the import, Basil's own commits:
- adapt the module to the fail-fast rules,
- add a multi-session DAG workflow that renders slow-motion **side-by-side review videos** for Basil to judge by eye. The left panel holds the contacts at the last Kinect frame; the right panel shows the interpolated contacts.

## Problem Statement

- **The gaps.** Kinect runs at 30 Hz and the merged CSVs run at the 1 kHz neural rate. So about 33 rows follow each Kinect anchor, and those rows have no contact data. Analysis currently forward-fills them, which turns every touch into a staircase of steps.
- **Haonan's fix.** He fills each gap with positions that move along the forearm surface, on geodesic paths. His code does not fit this repository as it stands:
  - It is an orphan branch with no shared history.
  - The branch commits about 55 MB of data.
  - The commits carry `Co-Authored-By: Claude` trailers.
  - The code has about 15 silent fallbacks.
  - It is not wired into the DAG.
  - Its example pairs raw-space CSVs with a registered-space PLY. Those are different coordinate spaces, so the pairing is inconsistent.
- **Why it has to be reviewed first.** Nobody has checked the interpolation across several sessions. Basil needs to see it before deciding whether it belongs in the canonical pipeline.

## Goals

### In Scope
1. **History import.**
   - Import Haonan's algorithm commits with his authorship and original author dates kept.
   - Keep only the algorithm files and his README, moved under `code/src/postprocessing/contact_interpolation/`.
   - Strip every `Co-Authored-By:` trailer and all data files.
   - Merge with `--no-ff --allow-unrelated-histories`.
2. **Haonan's branch stays intact.** `origin/dev-haonan-interpolate-contact-point` is never rewritten, force-pushed or deleted, and neither is any other `origin/dev-haonan-*` ref.
3. **Written authorship exception.** Record in `CLAUDE.md` an exception to the sole-authorship rule that covers exactly the imported commits. `CLAUDE.md` is gitignored (`.gitignore:147`), so that copy exists only locally; the tracked record is `docs/changelogs/contact-interpolation-import.md` (*The authorship exception*) plus the message of merge commit `2c40be8`.
4. **Fail-fast adaptation** of `surface_morph.py` and `interpolate_contact_points.py`:
   - package imports,
   - silent fallbacks replaced by raises,
   - anchor rule based on the Kinect frame index,
   - an explicit `is_interpolated` flag,
   - no extrapolation past an anchor.
5. **Review workflow.**
   - `code/scripts/contact_interpolation_review.py` together with `configs/contact_interpolation_review_dag.yaml`.
   - It runs over the review sessions **2022-06-14_ST13-01** and **2022-06-17_ST16-05**, listed via `kinect_configs`.
   - It writes an interpolated CSV for each block.
   - For each block, it writes one side-by-side review mp4 covering the whole block (every touch, speed and force), plus a chapters CSV that places each touch in the video (Decision D, replacing the earlier stratified touch choice).
   - It writes one review index per session (one row per block video), where Basil records his verdicts.
6. **Launcher.** Register the workflow in `configs/launcher.yaml` under Postprocess.
7. **Harden `interpolate_depth_field.py`** (Basil's decision, 2026-09-23; Phase 3b, Decision F). Moved here from Out of Scope. It is hardened as a standalone tool to the standard of `interpolate_contact_points.py`:
   - order-independent aggregation (true mean; `min` = deepest as default),
   - mandatory `units`, sign convention and vertex-count checks,
   - silent skips replaced by raises,
   - the shared anchor/gap rule.

   The review video does not use it; depth for the video is carried through the contact morph in a later step.
8. **Depth colouring of the review video** (Basil's decisions, 2026-09-23; Phase 3c, Decisions G and H):
   - carry the penetration depth through the contact interpolation, as a parallel column;
   - fill the contacts with inferno by depth on a fixed per-block range, keep finger identity as patch rings, add a colour bar;
   - draw the forearm in its real colours.
9. **Pipeline integration** (Basil's decision, 2026-09-23; Phase 5, Decisions L–S). Moved here from Out of Scope. Contact interpolation becomes the canonical postprocessing stage `interpolate_contacts_on_forearm`, between `center_on_receptive_field` and `aggregate_session`:
   - new stage folder `3_merged/<session>/blocks_contact_interpolated/` (CSV + the columns `contact_points_is_interpolated` and `in_valid_touch`, byte copy of the measured sidecar, interpolated depth-field parquet v3, report); the parquet was v2 at Phase 5 and became v3 (`touch_id`) with Decision 54;
   - `aggregate_session` reads it and also writes the session's interpolated depth-field parquet (session schema v2 since Decision 54);
   - the workflow no longer marks a skipped stage completed, and a failed session fails the batch after the others ran.
   The postprocessing viewers are not extended in this phase (Decision Q; idea note `viewer-contact-interpolated-stage.md`).

### Out of Scope
- Adding the new stage to the postprocessing viewers' stage lists (Decision Q).
- Comparing against, or replacing, the analysis repository's cubic `limit_area='inside'` 1 kHz interpolation (separate repository).
- A shaded-mesh PyVista renderer. Haonan's OpenCV projection renderer is extended instead (see Alternatives).
- Haonan's other scripts. `interpolate_test.py`, `inspect_rf_centered.py` and `plot_contact_depth_field.py` are not imported; the last one was "as received" from a third party and is not his work.

## Success Criteria

- [x] `git rev-parse origin/dev-haonan-interpolate-contact-point` equals `e4c264950630c0d1b6fff56516273f839bc90b5e` both before and after the work, and `git ls-remote origin 'dev-haonan-*'` gives the same output before and after. *Verified 2026-09-24 at 1c3f6dc:* `git ls-remote origin 'refs/heads/dev-haonan-*'` gives the three refs of the 2026-09-23 baseline unchanged (`dev-haonan-interpolate-contact-point` at `e4c2649…`), and `git rev-parse` gives the same tip.
- [x] On `feature/contact-interpolation`, `git log --format='%an <%ae>' -- code/src/postprocessing/contact_interpolation/` lists Haonan for the imported commits. `git blame surface_morph.py` credits him for the lines he wrote that were not changed later. *Verified 2026-09-24 at 1c3f6dc:* the module log lists 12 commits by `qsm9za <qsm9za@virginia.edu>` and 14 by Basil; `2c40be8^2` has 12 commits, all Haonan's; `git blame` of `surface_morph.py` gives 381 lines to Haonan and 384 to Basil.
- [x] `git log dev..feature/contact-interpolation --format=%B | grep -ci "co-authored-by"` returns `0`. *Verified 2026-09-24 at 1c3f6dc:* `0`.
- [x] No file larger than 1 MB, and no `.csv`/`.ply`/`.obj`/`.png`/`.parquet`, is reachable from `feature/contact-interpolation` that was not already reachable from `dev`. Check: `git rev-list --objects dev..feature/contact-interpolation` combined with `git cat-file --batch-check`. *Verified 2026-09-24 at 1c3f6dc:* no blob matches (the filter also covered `.mp4`/`.json`/`.npy`/`.npz`/`.tif`/`.pkl`); the largest new blob is this plan, 127 kB.
- [x] The workflow runs to completion on ST13-01 and ST16-05 and writes one review video and one chapters CSV per block: 4 for ST13-01, 16 for ST16-05. *Verified 2026-09-24 at 1c3f6dc:* `contact_interpolation_review/videos/` holds 4 (ST13-01) and 16 (ST16-05) full-block `_review.mp4` files, each with its `_chapters.csv`; every mp4 opens and reads a frame (OpenCV); `review_index.csv` has 4 and 16 rows.
- [x] Each chapters CSV has one row per touch: `single_touch_id`, trial, gesture, contact size, speed (cm/s), force, start and end in the video (`mm:ss.s`) and the number of anchor rows. *Verified 2026-09-24 at 1c3f6dc:* the on-disk chapters CSVs of ST13-01 and ST16-05 have exactly `review_touches.CHAPTER_COLUMNS`; `test_chapters_table_places_each_touch_in_the_video` passes.
- [x] A touch with more than one (or no) value of gesture, contact size, speed, force or trial makes the run raise. *Verified 2026-09-24 at 1c3f6dc:* `touches_from_block` checks every column of `review_touches.LABEL_COLS` (the five named here); tests `test_touch_with_two_speed_values_raises` and `test_touch_with_missing_label_raises` pass.
- [x] `review_index.csv` has one row per block video, with the columns session, block, gesture, contact size, video path, video duration, `skip_reason` (Decision 44), and the empty columns `verdict` and `notes`. The run refuses to overwrite one that holds a verdict or note. *Verified 2026-09-24 at 1c3f6dc:* `REVIEW_INDEX_COLUMNS` is this list and `test_review_index_columns_and_reviewer_protection` (columns, empty reviewer columns, `Refusing to overwrite`) passes. The full-block `review_index.csv` files on disk (ST13-01: 4 rows, ST16-05: 16 rows, no verdict yet) were written before Decision 44 and have no `skip_reason` column; a re-render writes it.
- [x] **Max-speed review videos (Decisions 42–46):** with `touch_filter: {speed: session_max}`, each block's video holds only its touches at the session max speed, back to back with separator cards; names carry `max<speed>cms`; the index is `review_index_max_speed.csv`; `speed: all` renders frame-identically to the code before (synthetic tests). ST14-04 block 01 sample rendered from `pipeline_stage`.
- [x] Video and chapters file names carry the block's gesture and contact size (Decision I), e.g. `block-order-01_tap_1-finger_review.mp4`; an unmapped value or a block mixing gestures or contact sizes raises. *Verified 2026-09-24 at 1c3f6dc:* the ST13-01 and ST16-05 files carry these names on disk; `test_review_file_name_mixed_block_raises` and `test_filename_labels_option_is_validated` pass.
- [x] Every review video shows, on each frame, the time, the Kinect frame index, the current touch (id, trial, speed, force) or "no touch", and a MEASURED/INTERPOLATED/NOT FILLED label. It plays at a slow-motion factor set in the YAML. *Verified 2026-09-24 at 1c3f6dc:* a frame of ST16-05 block 01 (video frame 11 569) shows `t = 35.384 s`, `Kinect frame 1051`, `touch 14  trial 4 … 9 cm/s / force light`, the NOT FILLED badge and `playback x0.091 of real time (11.0x slower)`; the header is drawn by the same code on every frame; `test_anchor_labels_mark_the_rows_between_touches` covers "no touch".
- [x] **Depth colouring** (`colour_by: depth`, the shipped value): in both panels the contacts are filled with inferno by penetration (`-signed_depth_mm`) on the block's fixed range `(-max(signed), -min(signed))` from its depth-field parquet, each finger patch keeps a stable ring colour, and a colour bar labelled "penetration depth (mm)" shows the range. `colour_by: patch` still renders. Verified on ST13-01 block 01 (range 0.00–6.51 mm).
- [x] **Depth through the morph:** the interpolated CSV carries `contact_depths_interpolated`, one signed depth per point of `contact_points_interpolated`, in the same order: the measured depths on anchor rows (joined to the parquet by order; count and `vertex_id` asserted), the blended depths on filled rows, each within its two anchors' measured range (asserted). Positions are unchanged: on ST13-01 block 01 `contact_points_interpolated` is byte-identical to the previous output (106 200 / 106 200 rows, same SHA-256).
- [x] **Forearm colours:** the forearm is drawn in its per-vertex PLY colours (`red`/`green`/`blue`, loaded from the same file as the vertices; missing colours raise), faded 40 % towards white.
- [x] Anchor rows in the interpolated CSV match the input `contact_points` byte for byte. *Verified 2026-09-24 at 1c3f6dc:* `test_anchor_rows_verbatim_and_interpolated_flag` (same string object, unusual formatting kept) passes; in the stage, `contact_points` is not rewritten at all (Stage CSV criterion below).
- [x] Every interpolated point is ≤ 15 mm from the nearest forearm vertex. This is asserted in code, and the run fails if any point is further away. *Verified 2026-09-24 at 1c3f6dc:* `interpolation_rules.require_on_surface` is called on the morph endpoints and on every emitted point (`interpolate_contact_points.py:668,687`), with `max_surface_distance_mm: 15.0` in both shipped YAMLs; `test_endpoint_off_the_surface_raises` and `test_interpolated_point_off_the_surface_raises` pass.
- [x] `pytest` passes, including the new tests in `code/tests/test_contact_interpolation.py`. *Verified 2026-09-24 at 1c3f6dc:* 1 017 passed, 7 skipped.
- [x] `grep -rn "from analysis\|import analysis" code/` returns zero hits. *Verified 2026-09-24 at 1c3f6dc:* 0 hits.
- [x] **Stage order** (Phase 5): the Python stage list of `postprocess_workflow_kinect_auto.py` and the tasks of `configs/postprocess_workflow_kinect_auto_dag.yaml` are the same sequence, with `interpolate_contacts_on_forearm` between `center_on_receptive_field` and `aggregate_session`, each task depending on the one before (test).
- [x] **Stage CSV:** identical to the `blocks_rf_centered` input, byte for byte, except one appended column `contact_points_is_interpolated` (bool); `contact_points` unchanged. Verified on ST14-04 (3 blocks, scratchpad run).
- [x] **Sidecar copy:** the measured `_contact_depth_field_pca-xyz.parquet` in `blocks_contact_interpolated/` is byte-identical to the input's.
- [x] **Interpolated depth field v2:** reads back through `read_block_depth_field`; metadata carried from the sidecar unchanged; measured rows are the sidecar's rows verbatim (duplicates kept); per row, the vertex set equals the interpolated cell's and the flagged rows are exactly the filled rows. On ST14-04 block 03 the filled positions and depths equal the review harness's string cells (24 735 rows, 2 544 699 points).
- [x] **Review outputs unchanged by the refactor:** the review CSV of a synthetic block has the same SHA-256 as before (test).
- [x] **aggregate_session:** concatenates CSVs and interpolated parquets (`block_order_id` as a string, `row` per block), copies the PLY, and raises on an empty list, an unreadable block, a name without `block-order-NN` or a missing PLY (tests).
- [x] **Workflow guard:** an empty list parameter raises inside the executor (stage FAILED, never completed); a failed session does not stop the batch, which then raises with a failure summary (tests).
- [x] **Phase 6:** the 11 checked sessions recomputed through the workflow (orchestrator). All 11 sessions (99 blocks) complete and verified on 2026-09-24, after the resume at 3876e32 (Decision U).

## Definitions

- **Haonan's branch intact:** the ref `refs/heads/dev-haonan-interpolate-contact-point` on `origin` still points at `e4c2649…`. No push of any kind is made to any `dev-haonan-*` ref. All rewriting happens in a throwaway clone under the scratchpad directory, never in the working repository.
- **Imported commit:** a commit produced by `git filter-repo` from Haonan's branch. Its author name, email and author date are unchanged. Its tree holds only the kept paths. Its message is unchanged except that `Co-Authored-By:` lines are removed. Commits left empty by the filtering are pruned, so the imported count may be below 15; the merge commit message records the actual count.
- **Anchor row:** a row of the review-stage CSV where `frame_index` is not null. These are the Kinect-frame rows, about 3% of rows. The 1 kHz neural rows between them have `frame_index`, `trial_id` and `*_metadata` set to NaN. This matches what `kinect_anchor_rows()` uses in `postprocessing/gui/stage_depth_field.py:752`.
- **Touch:** the anchor rows of one block that share the same `single_touch_id`, where `single_touch_id` is not NaN and not 0. There is no block-id column in the per-block CSVs, so the block id is parsed from the filename with `block-order-(\d+)`, and the script raises if the filename doesn't match. Each touch carries exactly one value for each of `type_metadata`, `contact_area_metadata`, `speed_metadata` and `trial_id`; a touch with more than one value for any of these raises. This was checked on both sessions: 0 violations.
- **Review video:** one per block, from the block's first to its last anchor row, so it holds every touch and the time between touches. Its header names the current touch (the touch of the last anchor at or before the row) or shows "no touch". Force, speed and trial are shown per touch, not stratified. (Decision D replaces the earlier *review cell* stratification: gesture × contact size × speed, `n_touches_per_cell`, `speed_levels_cm_s`, `expected_missing_cells`.)
- **Chapters:** per block, one row per touch with its start and end time in the video, so Basil can jump to a given speed (e.g. 9 or 24 cm/s).
- **Max-speed review video** (Decisions 42–45): with `touch_filter: {speed: session_max}`, a block's video holds only its touches at the *session max speed* (the highest `speed_metadata` over every touch of the session's block CSVs), in time order, each from its first to its last anchor row at the whole block's row sampling (so each touch keeps the frames it has in the full-block video), with a separator card of `separator_frames` frames between two touches. A block without such a touch gets no video.
- **Review output names** (Decision I): a block's video and chapters are named after its touch characteristics, `videos/<block>_<gesture>_<contact size>_review.mp4` and `videos/<block>_<gesture>_<contact size>_chapters.csv`, e.g. `block-order-01_tap_1-finger_review.mp4`. The slugs come from the required YAML option `filename_labels` (`gesture`: `type_metadata` value → slug; `contact_size`: `contact_area_metadata` value → slug). A block must hold exactly one gesture and one contact size over its touches, and each must be mapped; otherwise the run raises. `review_index.csv` `video_path` points to the named mp4.
- **Nerve-recorded span** (Decision J): the rows of a block from its first to its last row with a nerve time (`time_nerve` not NaN). The Kinect recording can start before or outlast the nerve recording, so rows without a nerve time are allowed only as a contiguous head and/or tail of the block; a row without one between two timed rows raises. Anchors outside the span are excluded from the anchor set before the gap rule runs, so no gap is formed across or into the head or tail. The rule is `interpolation_rules.clip_anchors_to_nerve_span`, used by both gap-filling tools and by the review render.
- **Interpolable gap:** the rows strictly between two anchor rows whose Kinect frame indices differ by exactly 1 **and** that both have at least one contact point **and**, under `touch_scope: within_touch` (Decision 54, shipped), that both lie in the same *validated touch*. Every other gap is left empty, with `is_interpolated = False`, and counted in the log by reason: `onset`, `offset`, `frame_skip`, `no_contact` or `touch_boundary` (a gap that passes the frame and contact rule but whose two anchors are not in one validated touch). Under `touch_scope: any` the touch labels are not consulted (the rule before Decision 54) and `touch_boundary` is 0.
- **Validated touch** (Decision 54): the value of `single_touch_id` on a Kinect-frame (anchor) row. `> 0` means the row belongs to that validated touch; `0` means it is outside any touch, or in a touch rejected at review (`review_single_touches.py:88,160-165`). `single_touch_id` exists only on anchor rows (NaN on the 1 kHz rows). Every anchor row must carry an integer ≥ 0, or the stage raises (checked on all 99 `blocks_rf_centered` blocks of the 11 sessions: no anchor without a label, no label off an anchor).
- **`in_valid_touch`** (Decision 54): an int column the stage appends to its CSV, after `contact_points_is_interpolated`; 0 = not in a validated touch, otherwise the touch id. On an anchor row it equals `single_touch_id`; on the 1 kHz rows it is carried forward from the previous anchor, up to the next one; the rows before the first anchor hold 0; the rows outside the nerve-recorded span keep the carried value (the column is defined on every row, although those rows are never interpolated). The interpolated parquet records it per entry as `touch_id` (int32). With `within_touch`, every interpolated row has `in_valid_touch > 0` (asserted by the stage).
- **Review stage (source space):** the three matched artefacts of the same postprocessing stage:
  - `3_merged/<session>/blocks_rf_centered/*_merged_data_pca-xyz.csv`
  - `3_merged/<session>/forearm_rf_centered/<session>_forearm.ply`
  - the matching `_contact_depth_field_pca-xyz.parquet` (used only for its `reference_ply_vertex_count`)

  The stage is set by the required option `source_stage: rf_centered | pca_calibrated`. There is no default.
- **Slow-motion factor:** `playback_fps × sample_every_n_rows / 1000` (corrected in Phase 3: the earlier `playback_fps / (1000 × sample_every_n_rows)` contradicted its own example). For example, 30 fps rendering every 3rd row gives 30 / 333 ≈ 0.09×, which is about 11× slower than real time. The renderer prints the factor actually achieved (real span / video length) in each frame's header.

---

## Technical Design

### Approach

**A. History import** (Phase 1). This is done only in a throwaway clone, and only after Basil approves each destructive step.

```bash
S=<scratchpad>/haonan-import
git clone --no-local --single-branch --branch dev-haonan-interpolate-contact-point \
    git@github.com:LHTMR/social-touch-semi-controlled.git "$S"
cd "$S"
git remote remove origin                       # the clone can never push back
git filter-repo \
  --path code/surface_morph.py --path code/interpolate_contact_points.py \
  --path code/interpolate_depth_field.py --path code/interpolate_video.py \
  --path README.md \
  --path-rename code/:code/src/postprocessing/contact_interpolation/ \
  --path-rename README.md:code/src/postprocessing/contact_interpolation/README.md \
  --message-callback 'import re; return re.sub(rb"(?mi)^co-authored-by:.*\n?", b"", message).rstrip() + b"\n"'
# back in the working repo:
git fetch "$S" dev-haonan-interpolate-contact-point:import/haonan-contact-interpolation   # local-only ref
git switch -c feature/contact-interpolation dev
git merge --no-ff --allow-unrelated-histories import/haonan-contact-interpolation \
  -m "merge(contact-interpolation): import Haonan's geodesic contact interpolation"
git branch -D import/haonan-contact-interpolation   # local temp ref only
```

- **Rename order.** `--path` filters on the original paths, and the renames are applied after it. Phase 1 checks the exact rename behaviour with `--dry-run` before running for real.
- **Other files' history.** Any history those files had under other names is followed only if it was under the kept paths. The report lists which of the 15 commits survived.
- **The merge commit and the pre-commit hooks.** The merge commit is Basil's. The hooks block commits to `main`/`dev` only, and this merge is on a feature branch.

**B. Adaptation** (Phase 2, Basil's commits, one concern per commit).
- **Package imports.** `from surface_morph import …` becomes `from .surface_morph import …`. `__init__.py` exports the public API.
- **Split pure logic from CLI/I/O.** The morph functions take arrays and anchor indices and return arrays plus flags. Haonan's `main()` CLIs are kept as thin wrappers, so his standalone use still works.
- **Anchor rule.** The row-count gap rule (`--max-gap 33`) is replaced by the frame-index rule in *Definitions*. This removes the 33-vs-34-row defect.
- **Anchor rows.** Anchor rows are copied through verbatim. A new column `contact_points_is_interpolated` (bool) marks the filled rows, which makes the measured-vs-interpolated difference explicit rather than hidden.
- **Fallbacks become raises** (line numbers are Haonan's tip):
  - `surface_morph.py:82-83` (a cell that isn't a string becomes `[]`)
  - `:92-96` (malformed triplets skipped)
  - `:254-255` (an empty block becomes `single`)
  - `:284-288` + `:448` (an unreachable geodesic leaves the point at its source)
  - `:334-335` (an infinite cost replaced by 10× the largest finite cost)
  - `:365-366` (an empty share forced to one vertex)
  - `interpolate_contact_points.py:165-169` (missing time column)
- **Degenerate-case fallbacks that stay.** `:205-206` (all clusters too small means one group) remains, because it is a legitimate definition of a patch rather than a fallback. It gets a documenting comment at the call-site, as `CLAUDE.md` requires for explicitly requested exceptions.
- **On-surface check.** A post-condition asserts that every emitted point is ≤ 15 mm from a PLY vertex (the knowledge-base precedent `bug-rf-explorer-nearest-vertex-distance.md`).
- **Parsing.** Haonan's parser is kept, because importing `preprocessing.forearm_extraction` would pull in open3d/GL. It is hardened to raise, and a test asserts that it gives the same result as `csv_spatial_transformer.parse_contact_points` on shared fixtures. Bulk parsing uses the flat-list → single `reshape(-1, 3)` pattern (`bug-rf-explorer-contact-parsing-scale.md`).
- **Consistency check on inputs.** The PLY vertex count must equal the parquet's `reference_ply_vertex_count`, and a mismatch raises. This check applies to both allowed source stages.

**C. Review harness** (Phase 3).
- **`review_video.py`** extends Haonan's `interpolate_video.py` renderer (OpenCV projection, no OpenGL, colours by patch):
  - The same touch is rendered twice at each sampled row: *held original* | *interpolated*. The two canvases share one view and bounding box.
  - The two canvases are joined with `np.hstack` into one mp4.
  - Optional third panel: the Kinect RGB frame, read with `VideoMP4Manager(..., ColorFormat.RGB)`. This is a read-only MP4 colour read, so it does not bypass the single-path rule for depth.
  - Forearm vertices are drawn as a faint background cloud, so the contacts have context on the arm.
  - Each frame carries a header strip with the session, block, touch id, `time_nerve`, Kinect frame index and a MEASURED/INTERPOLATED badge.
- **Workflow script.** `contact_interpolation_review.py` follows the `postprocess_workflow_kinect_auto.py` pattern:
  - `DagConfigHandler` → `resolve_session_configs` → group by `session_id` → a `TaskExecutor` per stage.
  - Two tasks: `interpolate_contacts` → `render_review_videos`. Both are guarded by `should_process_task(input_paths, output_paths)`.
- **Outputs** go to a new folder, so no canonical stage folder is touched: `3_merged/<session>/contact_interpolation_review/`, containing
  - `<block>_contact-interpolated.csv`
  - `<block>_interpolation_report.json` (counts per gap reason, run parameters, source commit `e4c2649`)
  - `videos/<block>_<gesture>_<contact size>_review.mp4` and `videos/<block>_<gesture>_<contact size>_chapters.csv` (Decision I; e.g. `block-order-01_tap_1-finger_review.mp4`)
  - `review_index.csv` (one row per block video, see Success Criteria), for Basil to fill in `verdict` and `notes`
- **Whole-block videos** (Decision D). Each block is rendered from its first to its last anchor row. Touches are the anchor rows sharing one `single_touch_id` (label-consistency checks as in *Definitions*); they label the header and the chapters CSV, and the contact trail is cleared when the touch changes.
- Every option is required in the YAML, so there are no defaults in code.

### Alternatives Considered

| Approach | Pros | Cons | Decision |
|----------|------|------|----------|
| filter-repo + unrelated-histories merge (Option A) | Haonan keeps his authorship and blame; the data and trailers are removed; the origin branch is untouched | Imported commits get new IDs; needs a documented exception to the authorship rule | **Chosen** (Basil's decision) |
| Copy as one Basil commit, with credit in docstrings | No history rewriting; keeps the authorship rule as it is | Blame shows Basil; the 15 commits of provenance are lost | Rejected |
| `git subtree add` without filtering | One command | Brings in the 55 MB of data and the trailers; paths not moved, so `blame --follow` is weak | Rejected |
| Review in raw space (`blocks_filtered` + `_unified_registered.ply`), as in Haonan's README | Earliest data | The spaces don't match (raw CSV vs registered PLY); his own vertex-count check rejects it | Rejected |
| Review in the `rf_centered` stage (value set in the shipped YAML; the code has no default) | The CSV, PLY and parquet are one consistent space; contacts are already snapped to vertices; it is the final pipeline output | Downstream of ICP, projection and PCA, so upstream errors are mixed in | **Chosen**; `pca_calibrated` stays selectable |
| Extend Haonan's OpenCV renderer for side-by-side | Code exists and is his; no OpenGL (Open3D offscreen is unsupported on Windows here, see `issue-open3d-filament-opengl-crash.md`); cluster colours already show patch integrity | Points only, no shaded surface | **Chosen** |
| New PyVista `Plotter(shape=(1,2), off_screen=True)` renderer | Shaded mesh; the repo has a precedent (`scene_viewer_video_maker.py`) | New code; VTK offscreen quirks; leaves Haonan's renderer as dead code | Deferred; revisit if the review video is hard to read |

### Architecture & Module Contracts

| Module / layer | Responsibility | Inputs → Outputs | Must NOT know about |
|----------------|----------------|------------------|---------------------|
| `contact_interpolation/surface_morph.py` | Surface graph, geodesics, patch clustering, matching, path walking | vertices (N×3 mm), point sets, t → vertex ids / points | CSV columns, file paths, sessions, DAG, pipeline stages |
| `contact_interpolation/interpolate_contact_points.py` | Fill interpolable gaps in a contact-points column, carrying each point's depth (Phase 3c) | `DataFrame`, anchor row indices + frame indices, surface model, measured depths as arrays (`MeasuredDepths`: frame, vertex id, signed depth), the touch label of each row as an array (`touch_ids`, Decision 54) + `touch_scope`, params → `DataFrame` (+`contact_points_is_interpolated`, + the depth column) + gap-reason counts | file paths (the parquet is read by the caller, `read_measured_depths`), the touch-label column (the caller passes its values), session layout, rendering, DAG |
| `contact_interpolation/review_video.py` (from Haonan's `interpolate_video.py`) | Draw side-by-side frames and encode mp4; fit the forearm into the panel (centred, small margin) for the camera it is given | contact + depth cells, flags, forearm vertices + RGB colours, a `ReviewCamera`, the block's penetration colour range, optional RGB frame source, render params (`colour_by`) → mp4 path | interpolation algorithm, session layout, DAG, how the colour range is computed, how the camera was obtained (Decision K) |
| `contact_interpolation/review_camera.py` (added by Decision K) | The point panels' camera: `ReviewCamera` (proper rotation: image right, viewing direction, image up), `auto_pca_camera`, `camera_from_elev_azim`, the `camera` YAML option (`CameraOptions`: mode, per-session overrides) | forearm vertices + contact points → camera; elevation/azimuth → camera; option mapping → validated options | files, block CSVs, DAG, rendering layout |
| `contact_interpolation/review_touches.py` (added in Phase 3) | Touches from anchor rows (label checks), per-anchor header labels, chapters table, `review_index.csv` and its reviewer protection; video/chapters file names from the block's gesture and contact size (`FilenameLabels`, `block_filename_label`, Decision I) | block `DataFrame` + anchor rows → touches; touches + sampled rows → chapters; rows → CSV; touches + label mapping → file names | folders, DAG, algorithm, rendering |
| `contact_interpolation/review_touch_filter.py` (added by Decisions 42–45) | Which touches a video shows: the `touch_filter` option (`speed_filter_from_options`), `session_max_speed`, `touches_at_speed`, the speed file tag (`speed_tag`), the per-touch video segments and separator cards (`touch_segments`, `VideoCut.plan`) | touches + the block's anchors + sampling → segments, touches of the chapters, header note | files, folders, DAG, idempotency, drawing |
| `contact_interpolation/review_tasks.py` (added in Phase 3) | File-level tasks: one block CSV → interpolated CSV + report JSON; one block → one mp4 + chapters CSV (with the session camera it is given); one block CSV → its distinct contact positions (`read_contact_positions`, Decision K) | resolved paths + params → files | DAG, idempotency, session discovery |
| `contact_interpolation/interpolation_rules.py` (added in Phase 3b) | Rules shared by both gap-filling tools: anchor and gap rule, gap-reason counts, nerve-recorded span (Decision J: `nerve_recorded_span`, `clip_anchors_to_nerve_span`), on-surface check, reference-forearm vertex-count and id-range checks; depth rules (Phase 3c: order-independent `aggregate_by_key`, endpoint-depth lookup, anchor-range bound); touch rules (Decision 54: `touch_ids_at_anchors` validation, `apply_touch_scope` → `touch_boundary`, `touch_id_per_row` for `in_valid_touch`) | anchor rows + frame indices + contact counts → gap reasons; per-anchor touch labels + scope → kept gaps + `touch_boundary`; anchors + labels → touch id per row; points + KD-tree → raise; metadata / ids + vertex count → raise; keys + depths → one depth per key | column names, file paths, sessions, DAG |
| `contact_interpolation/interpolate_depth_field.py` (hardened in Phase 3b) | Fill interpolable gaps of a per-vertex depth field; read/write its parquet. Reads no touch labels, so applies no touch scope (`touch_boundary` always 0, Decision 54) | depth table + anchor rows + frame indices + times + surface model + params → long-form table (`is_measured`) + gap-reason counts + contact mode; CLI: required paths → one parquet per block | `postprocessing.gui`, `preprocessing` (heavy package roots), session layout, rendering, DAG |
| `code/scripts/contact_interpolation_review.py` | Orchestration: resolve sessions and stage paths, run the two tasks, idempotency; choose each session's camera once (override, or `auto_pca` from the forearm and the distinct contact positions of all its blocks) and pass it to every block's render | DAG YAML → files under `contact_interpolation_review/` | algorithm internals |
| `configs/contact_interpolation_review_dag.yaml` | Declare sessions, `source_stage`, `source` (Decision 39), render and interpolation options (`touch_scope: within_touch`, equal to the postprocess YAML, Decision 54; `camera: {mode: auto_pca, overrides: {}}`, Decision K; `touch_filter: {speed: all}` and `separator_frames: 15`, Decisions 42–43) | — | — |
| `contact_interpolation/interpolate_contact_points.py` (Phase 5 addition) | `interpolate_contact_morph` returns a `ContactMorph`: the long-form table (`row`, `vertex_id`, `signed_depth_mm`, `is_measured`) plus the review string columns derived from it (`contact_cells_from_morph`); `interpolate_contact_column` is a thin wrapper returning `(columns, counts)` | as above → table + columns + counts + resolved contact mode | file paths, parquet schemas, DAG |
| `contact_interpolation/interpolation_params.py` (Phase 5) | The eight interpolation options (`touch_scope` added by Decision 54), exact key set and types validated (`InterpolationParams.from_options`); shared by the review harness and the stage | options mapping → `InterpolationParams` | files, DAG handler, algorithm |
| `contact_interpolation/interpolated_depth_field_io.py` (Phase 5) | Writer/reader of the block table (`contact_depth_field_interpolated` v3, `touch_id` int32 added by Decision 54) and the session table (`contact_depth_field_interpolated_session` v2): schema, dtypes, carried metadata, atomic writes, raises on unknown values; the readers accept only these versions and refuse block v2 / session v1 with a message to recompute | table + metadata → parquet; parquet → validated table + metadata | sessions, folders, DAG, algorithm |
| `contact_interpolation/pipeline_stage.py` (Phase 5) | File-level task of the stage: one `blocks_rf_centered` block → CSV + flag + `in_valid_touch` (text-level append, Decision 54), sidecar byte copy, v3 parquet from the morph table (with `touch_id`), report; per-row CSV↔parquet assertions; reads `single_touch_id` and passes it to the morph as an array | resolved paths + surface + params → 4 files | idempotency, folder layout, session discovery, DAG |
| `code/scripts/_5_postprocessing/interpolate_contacts_on_forearm.py` (Phase 5) | Stage driver: option validation, input checks, per-block `should_process_task` / `clean_task_outputs`, lazy surface build, output naming | CSV list + sidecars + PLY + options → output CSVs + interpolated parquets | algorithm internals |
| `postprocessing/depth_field_stage_io.py` (Phase 5 addition) | `interpolated_depth_field_path_for_csv`: `<block>_merged_data_pca-xyz.csv` → `<block>_contact_depth_field_interpolated_pca-xyz.parquet` | path → path | stages, DAG |
| `code/scripts/_4_merging/aggregate_blocks_session.py` (Phase 5) | Session CSV + session interpolated parquet + PLY copy; fail-fast on every input | block CSVs + parquets + PLY → 3 files | algorithm |
| `code/scripts/postprocess_workflow_kinect_auto.py` + `configs/postprocess_workflow_kinect_auto_dag.yaml` (Phase 5) | Stage list and DAG with the new task; empty-list guard raises; batch continues past a failed session then raises | DAG YAML → stage outputs | algorithm internals |

```
code/src/postprocessing/contact_interpolation/
├── __init__.py                     # Basil: public API exports
├── README.md                       # Haonan (imported), + Basil note on in-repo usage
├── surface_morph.py                # Haonan → hardened
├── interpolate_contact_points.py   # Haonan → hardened, frame-index anchor rule
├── interpolation_rules.py          # Basil (Phase 3b): anchor/gap rule, surface and forearm checks
├── interpolate_depth_field.py      # Haonan → hardened in Phase 3b (standalone, not wired)
├── review_camera.py                # Basil (Decision K): per-session camera of the point panels
├── review_touch_filter.py          # Basil (Decisions 42-45): max-speed touch selection and segments
└── review_video.py                 # Haonan's interpolate_video.py, renamed + side-by-side
code/scripts/contact_interpolation_review.py
configs/contact_interpolation_review_dag.yaml
code/tests/test_contact_interpolation.py
```

**Dependencies:**
- `interpolate_contact_points.py` and `surface_morph.py` use only numpy, pandas, scipy and open3d. open3d is used only to read PLY files; `plyfile`-style reading via pandas/numpy is preferred if that drops open3d from the leaf module, and Phase 2 decides.
- `review_video.py` uses cv2 and numpy.
- None of the dependencies are new: open3d, scipy and opencv are already in `requirements.txt`.

---

## Implementation Plan

### Phase 1: History import (Haonan-authored commits + merge)
**Started:** 2026-09-23
**Completed:** 2026-09-23
**Goal:** Haonan's algorithm code is on `feature/contact-interpolation`, credited to him, with no data and no trailers. His branch on origin is unchanged.

- [x] 1.1 Record the baseline: `git rev-parse origin/dev-haonan-interpolate-contact-point` and `git ls-remote origin 'dev-haonan-*'`, saved to the scratchpad.
- [x] 1.2 Make the throwaway clone in the scratchpad (`--single-branch`) and remove its `origin` remote.
- [x] 1.3 Run `git filter-repo --dry-run` with the path, rename and message options. Check the kept paths and the stripped trailers. **Ask Basil to approve the real run.**
- [x] 1.4 Run filter-repo. List the surviving commits (author, date, subject).
- [x] 1.5 In the working repo: `git status` must be clean apart from the known untracked `docs/for-collaborators/`. Fetch into the local ref `import/haonan-contact-interpolation`, then create `feature/contact-interpolation` from `dev`.
- [x] 1.6 `git merge --no-ff --allow-unrelated-histories`. The merge message lists the source tip `e4c2649`, the number of imported commits, the removed paths and the reason for the exception.
- [x] 1.7 Delete the local temp ref and the scratch clone. Re-run the checks from 1.1 and compare with the baseline.
- [x] 1.8 Add the authorship exception to `CLAUDE.md` ("Authorship" section), naming the merge commit.

**Files Modified:** the 5 imported files (Haonan-authored); `CLAUDE.md`.

**Dependencies:** None.

### Phase 2: Fail-fast adaptation (Basil commits)
**Started:** 2026-09-23
**Completed:** 2026-09-23
**Goal:** The module imports as a package, raises on invalid input, marks the interpolated rows and never extrapolates.

- [x] 2.1 Add `__init__.py`, switch to package-relative imports, and rename `interpolate_video.py` → `review_video.py` with `git mv`, so the history follows the file.
- [x] 2.2 Split the pure functions from the CLI/I/O. Haonan's CLIs are kept as thin wrappers with no default data paths (paths are required arguments).
- [x] 2.3 Replace the silent fallbacks listed in Approach B with `ValueError` or `RuntimeError`, with context (block, row, frame). Document the one fallback that is deliberately kept at its call-site.
- [x] 2.4 Implement the frame-index anchor rule and the gap-reason counts. Confirm the name of the Kinect frame-index column against `kinect_anchor_rows()`.
- [x] 2.5 Pass anchor rows through verbatim and add the `contact_points_is_interpolated` column.
- [x] 2.6 Add a ≤ 15 mm on-surface post-condition, and check the PLY against the parquet vertex count.
- [x] 2.7 Mark `interpolate_depth_field.py` as not hardened in its docstring. Write the idea note `docs/development/plans/ideas/harden-depth-field-interpolation.md`.

**Files Modified:** `code/src/postprocessing/contact_interpolation/*`; `docs/development/plans/ideas/harden-depth-field-interpolation.md`.

**Phase 2 findings (for Basil before Phase 3; resolved by Decisions A and C):**
- `kinect_anchor_rows()` tests `time_kinect`, not `frame_index`. On ST13-01 block 01 the two non-null masks are identical (3186 anchors). The CLI takes anchors from `frame_index`, as *Definitions* says; the pure function receives them from its caller.
- The `nearest_share` raise (`:365-366`) fires on real whole-hand data. ST13-01 in multi mode: block 02 raises on 498 of 1743 interpolable gaps, block 04 on 121 of 990, block 03 on 1 of 2765. Block 01 (single mode) completes: 882 gaps, 28 515 rows filled, anchors byte-identical. As implemented, Phase 3 cannot run on whole-hand blocks until this is decided.
- The ST16-05 `forearm_rf_centered` PLY has 17 929 vertices, not ~1.8k. All-pairs geodesics would need about 2.6 GB (distances) + 1.3 GB (predecessors). See the `max_vertices` risk.

**Dependencies:** Phase 1.

### Phase 3: Review harness
**Started:** 2026-09-23
**Completed:** 2026-09-24 (3.6 resolved: superseded by the review from the pipeline stage's outputs, Decision 39, and the max-speed review videos, Decisions 42–46; see Phase 6 notes)
**Goal:** One command renders side-by-side review videos for every block of every listed session.

- [x] 3.1 `review_video.py`:
  - side-by-side composition of held-original | interpolated
  - header strip and MEASURED/INTERPOLATED badge
  - faint forearm background
  - optional RGB panel (`include_rgb: bool`)
  - Row sampling and fps give the slow-motion factor, which is written into the video header.
- [x] 3.2 `code/scripts/contact_interpolation_review.py`:
  - DAG orchestration, the two tasks, `should_process_task` / `clean_task_outputs`
  - `logging.basicConfig`
  - raises if any stage file (CSV, PLY or parquet) is missing for a listed session
- [x] 3.3 `configs/contact_interpolation_review_dag.yaml`. Every option is required:
  - sessions: `kinect_configs: [valid_configs_ST13-01, <ST16-05 config folder>]`; Phase 3 confirms the ST16-05 folder name under `configs/kinect_configs/`.
  - source: `source_stage: rf_centered` (the selection options `speed_levels_cm_s`, `expected_missing_cells`, `n_touches_per_cell`, `seed` were removed by Decision D)
  - rendering: `sample_every_n_rows`, `playback_fps`, `include_rgb`
  - interpolation: `cluster_eps_mm`, `min_cluster_size`, `k_neighbours`, `contact_mode`
  - `force_processing`
- [x] 3.4 Register the workflow in `configs/launcher.yaml` under Postprocess.
- [x] 3.5 Touches per block (label-consistency raises), chapters CSV per block, `review_index.csv` writer (one row per block). Replaces the stratified selection (Decision D).
- [x] 3.6 Run on ST13-01 (blocks 01–04) and ST16-05 (blocks 01–16). Hand Basil the `review_index.csv` paths for visual review. First a one-block sample (ST13-01 block 01) for Basil's check. *Resolved, superseded:* the full-block videos of both sessions exist (4 + 16, each with its chapters CSV and a row in `review_index.csv`), but the review now renders from the canonical stage's outputs (`source: pipeline_stage`, Decision 39), and the set handed to Basil is the max-speed videos of all 11 sessions (`review_index_max_speed.csv`, Decisions 42–46; Phase 6 notes).

**Files Modified:** `code/src/postprocessing/contact_interpolation/review_video.py`, `code/scripts/contact_interpolation_review.py`, `configs/contact_interpolation_review_dag.yaml`, `configs/launcher.yaml`; new `contact_interpolation/review_touches.py` and `review_tasks.py` (see Module Contracts); `surface_morph.py`, `interpolate_contact_points.py`, `interpolate_depth_field.py` (Decisions A and C); `code/tests/test_contact_interpolation.py`; `docs/development/plans/ideas/empty-share-leave-unfilled.md`.

**Phase 3 notes:**
- YAML options added beyond the list above, all required: `precision_decimals`, `max_surface_distance_mm`, `geodesic_cache_sources`, `camera` (`view_elev_deg`, `view_azim_deg` before Decision K).
- Row sampling is Haonan's "aligned" scheme: each anchor interval gets `round(interval / sample_every_n_rows)` frames, so every Kinect frame lands on a video frame.
- `render_review_videos` refuses to overwrite a `review_index.csv` that already holds a verdict or note.
- Output names (Decision I): the script reads each block's touches before the `should_process_task` check, since the video and chapters paths it checks carry the block's gesture and contact size. The full run of 2026-09-23 was started before this change and writes the old names; a one-off helper outside the repository (`scratchpad/full-run/rename_outputs.py`, importing `block_filename_label` from `review_touches`) renames them afterwards and rewrites `review_index.csv` `video_path`, refusing to overwrite targets or an index holding a verdict or note.
- Haonan's standalone `review_video` CLI (lenient parser, silent skips, ST13-01 prefix) was removed; the workflow replaces it.
- The conda env is `social-touch` on this machine (no `social-touch-env`).
- 3.6 status (2026-09-23): a first run (per-touch design) was stopped after ST13-01 (4 interpolated CSVs + reports, 7 per-touch videos under `videos/<cell>/`, an old-format `review_index.csv`) and ST16-05 blocks 01–03 (interpolated only). The per-touch videos and old index are obsolete under Decision D; they were deleted in Phase 3c (the old index held no verdict or note) and `review_index.csv` was regenerated in the whole-block format. The whole-block sample for ST13-01 block 01 is at `videos/block-order-01_review.mp4` (+ `_chapters.csv`): 147 touches, 35 036 frames, 19:28 of video (0.091× real time, 11.0× slower), rendered in ~300 s; re-rendered with depth colouring in Phase 3c. The full run waits for Basil's check. ST13-01 blocks 02–04 and ST16-05 blocks 01–03 were interpolated before Phase 3c and have no depth column: the full run must re-interpolate them (`force_processing: true` on `interpolate_contacts`, or delete those CSVs), otherwise the render raises on the missing column.

**Dependencies:** Phase 2.

### Phase 3b: Harden depth-field tool
**Started:** 2026-09-23
**Completed:** 2026-09-23
**Goal:** `interpolate_depth_field.py` is correct and fail-fast as a standalone tool, to the standard of `interpolate_contact_points.py` (Decision F).

- [x] 3b.1 Move the shared rules to `contact_interpolation/interpolation_rules.py`: anchor validation, the gap rule and `GapReasonCounts`, the on-surface check, `check_reference_vertex_count`, and a new `check_vertex_ids_in_range` (logic of `validate_vertex_ids_against_reference`, copied because `contact_depth_field_io.py` cannot be imported without Open3D, OpenCV and PyQt5). The contact tool uses them unchanged.
- [x] 3b.2 Aggregation: `aggregate_by_key` (per-vertex sum / count for `mean`; `min` = deepest by default; `max`), order-independent bit for bit. It applies to duplicate `(frame, vertex)` input rows and to converging morph paths. Replaces the order-dependent pairwise fold `0.5 * (prev + depth)`.
- [x] 3b.3 Input contract in `load_depth_field`: schema version with `vertex_id`, `units == "mm"` and `sign_convention == "negative_is_penetrating"` required (a missing key raises), and column dtypes asserted. Vertex-count check mandatory; `vertex_id` range checked; stored points ≤ 15 mm from their vertex.
- [x] 3b.4 Silent skips become raises: missing time column, a frame spanning several CSV rows, a contacting frame with no CSV row, a block without its merged CSV (`--fields`/`--merged` paired by order, block tags must match), an empty morph, a non-finite output time.
- [x] 3b.5 Contact tool's anchor/gap rule (consecutive `frame_index`; `onset`/`offset`/`frame_skip`/`no_contact`), `empty_share_single_vertex`, ≤ 15 mm post-condition, and a per-gap bound check (interpolated depth within the anchors' [min, max]). `--max-frame-gap` removed.
- [x] 3b.6 Pure `interpolate_depth_table` + thin CLI with required paths. Output schema `contact_depth_field_interpolated` v1 (float64 depth, float32 x/y/z, int32 vertex_id, `is_measured`), atomic write, reader raising on an unknown schema or version; input metadata carried forward, plus parameters, gap counts and source commit `e4c2649`.
- [x] 3b.7 Tests in `code/tests/test_contact_interpolation.py` (synthetic): order-independent mean, min/deepest, units/sign/version, vertex count and range, the former silent skips, gap reasons, verbatim anchors, depth bounds, writer/reader contract, CLI.
- [x] 3b.8 Real data, ST13-01 `rf_centered`, outputs in the scratchpad only. Block 01 (single): 882 gaps, 28 515 rows, vertex sets identical to the contact tool on 28 515 / 28 515 rows. Block 02 (multi): 1743 gaps, 56 361 rows (same gap counts as the contact tool), vertex sets differ on 1670 rows (2.96%, median Jaccard 0.944); empty-share gaps 482 vs 498. Measured depths equal the input's per-vertex min on both blocks.
- [x] 3b.9 Remove the "NOT HARDENED" docstring section; document the remaining discrepancy in the module docstring and in `docs/development/plans/ideas/harden-depth-field-interpolation.md`.

**Files Modified:** `contact_interpolation/interpolate_depth_field.py`, `interpolate_contact_points.py`, `review_tasks.py`, `__init__.py`; new `contact_interpolation/interpolation_rules.py`; `code/tests/test_contact_interpolation.py`; `docs/development/plans/ideas/harden-depth-field-interpolation.md`.

**Phase 3b notes:**
- Known discrepancy (documented, not fixed): the depth tool clusters unique vertex ids after aggregation, the contact tool clusters raw CSV points (duplicates, ≤ 0.1 mm offsets). Whole-hand blocks differ on ~3% of interpolated rows; single-finger blocks agree exactly.
- The ST13-01 `blocks_rf_centered` parquets declare `coordinate_space: pca_calibrated`, yet their points pass the ≤ 15 mm check against the `forearm_rf_centered` PLY vertices their ids name. The tool carries the input's value forward unchanged. *Corrected in Phase 5 (Decision R):* the label is not stale. RF centring found no cluster for ST13-01 (`rf_center_origin.json` status `no_cluster_found`) and passed the data through untranslated, sidecar byte-copied, so `pca_calibrated` is the correct declaration by design; this holds for 7 of the 11 checked sessions.
- Block 02 holds one row with `signed_depth_mm = +7.6e-6`. The sign convention is therefore asserted on the metadata, not as `signed_depth_mm <= 0` per row.
- The pure function is named `interpolate_depth_table` so that the package export does not shadow the `interpolate_depth_field` submodule.

**Dependencies:** Phase 2.

### Phase 3c: Depth colouring
**Started:** 2026-09-23
**Completed:** 2026-09-23
**Goal:** The review video shows how hard each contact pressed, in both panels, and draws the forearm as it looks (Decisions G and H).

- [x] 3c.1 Shared depth rules in `interpolation_rules.py`: `aggregate_by_key` (moved from `interpolate_depth_field.py`, which now imports it), `depths_at_vertices`, `require_depths_within`, `DEPTH_BOUND_TOLERANCE_MM`. The depth-field tool uses them unchanged.
- [x] 3c.2 Depth through the contact morph (`interpolate_contact_points.py`):
  - `align_measured_depths` joins the depth-field rows to each anchor's contact points by order and asserts the count per frame, the `vertex_id` of every point (nearest vertex of the k-th CSV point = k-th parquet `vertex_id`), and that every depth frame is an anchor; duplicate vertices keep the deepest (`DEPTH_AGGREGATE = "min"`);
  - `interpolate_between` blends `(1 - t) * d_source + t * d_target` along each path (`blend_path_depths`), keeps the deepest on a vertex several paths reach (order-independent), and asserts every blended depth lies within the two anchors' range;
  - `interpolate_contact_column` takes `measured_depths` (arrays) and emits `contact_depths_interpolated` (`[d1 d2 ...]`, full float64 precision, aligned with the sorted vertices of `contact_points_interpolated`; anchor rows: the measured depths aligned with the verbatim cell). Positions are computed exactly as before.
- [x] 3c.3 I/O: `read_measured_depths` (through `load_depth_field`, so units, sign convention, schema version and dtypes are asserted); `review_tasks` writes the depth column and records the depth rules in the report JSON; `block_penetration_clim` / `penetration_clim` compute the per-block range `(-max(signed), -min(signed))` (replicated from `merging/contact_depth_field_series.py`, which pulls in the preprocessing tree).
- [x] 3c.4 `load_forearm_colours` in `surface_morph.py` (plyfile; raises without uint8 `red`/`green`/`blue`).
- [x] 3c.5 Renderer (`review_video.py`): required `colour_by: depth | patch`; inferno fill by penetration (OpenCV `COLORMAP_INFERNO` LUT; matplotlib is avoided in this env) on the block range, a depth outside it raises; patch rings (`RING_COLORS`: blues, greens, greys) 2 px around each patch; colour bar strip "penetration depth (mm)" with the range; forearm in its PLY colours (RGB→BGR, Python int tuples); NOT FILLED rows show nothing, MEASURED rows the measured depths.
- [x] 3c.6 Workflow and YAML: `colour_by: depth` (required); the forearm colours and the block parquet feed the render task (the parquet is now one of its idempotency inputs); the camera comment records the accepted view (the camera is replaced by Decision K).
- [x] 3c.7 Tests (synthetic): blend at t = 0 / 1, linear blend through a gap, depths within the anchors' range, deepest-wins on converging paths independent of order, verbatim anchor depths, count mismatch, `vertex_id` misalignment and orphan depth frame raise, depth-cell round trip, missing PLY colours raise, both `colour_by` modes render (fill pixels checked before encoding), colour bar ends and range, unknown `colour_by` raises. The end-to-end test now uses a full depth-field parquet.
- [x] 3c.8 Real data, ST13-01 block 01 only: re-interpolated (3186 anchors, 882 gaps, 28 515 rows filled; alignment asserts pass on all 1030 contacting frames), positions byte-identical to the previous CSV (checked in the scratchpad before overwriting); re-rendered the whole block with depth colouring (colour range 0.00–6.51 mm); three frames inspected (9 cm/s touch, 24 cm/s interpolated frame, between touches). The 7 obsolete per-touch videos were deleted and `review_index.csv` regenerated (one row, whole-block format).

**Files Modified:** `contact_interpolation/interpolation_rules.py`, `interpolate_contact_points.py`, `interpolate_depth_field.py`, `surface_morph.py`, `review_tasks.py`, `review_video.py`, `__init__.py`; `code/scripts/contact_interpolation_review.py`; `configs/contact_interpolation_review_dag.yaml`; `code/tests/test_contact_interpolation.py`.

**Phase 3c notes:**
- Legibility: with raw skin colours the darker (shadowed) forearm vertices read like shallow contacts at inferno's black end, so the forearm is faded 40 % towards white (`FOREARM_FADE`) and the trail darkened to mid-grey (150); the patch rings separate contacts from the forearm.
- The depth column is written at full precision so anchor depths are carried bit for bit; it roughly doubles the interpolated CSV (block 01: 50 MB → 96 MB).
- The mp4 grows with the colour bar and inferno detail (block 01: 661 MB, mp4v).

**Dependencies:** Phases 3 and 3b.

### Phase 4: Tests and docs
**Started:** 2026-09-23
**Completed:** 2026-09-23 (commit d833338)

- [x] 4.1 `code/tests/test_contact_interpolation.py` (see Testing Plan): 19 tests closing the Testing Plan gaps (parser parity with `csv_spatial_transformer`, patch merge/split, single-frame touch, multi-mode detection, single-forearm session path resolution).
- [x] 4.2 Documentation (see Documentation Plan): README *In-repo usage* section (Haonan's text unchanged), changelog `docs/changelogs/contact-interpolation-import.md`, knowledge-base note `note-importing-collaborator-history.md` and its index entry. The `CLAUDE.md` item is not part of this commit (the file is gitignored).

**Dependencies:** Phases 2–3. Tests for Phase 2 are written alongside it where practical.

### Phase 5: Pipeline integration
**Started:** 2026-09-23
**Completed:** 2026-09-23 (code, tests, ST14-04 smoke into the scratchpad; the in-place workflow run is part of Phase 6)
**Goal:** Contact interpolation is the canonical postprocessing stage `interpolate_contacts_on_forearm` (Decisions L–S).

- [x] 5.1 Morph table (Decision M): `interpolate_between` returns vertex ids instead of point tuples; `interpolate_contact_morph` returns `ContactMorph` (long-form table + the review columns derived from it by `contact_cells_from_morph`); `interpolate_contact_column` wraps it. `align_measured_depths` returns `AlignedDepths` (per-point ids kept). Review CSV byte-identical (synthetic SHA-256 test).
- [x] 5.2 `interpolation_params.py`: `InterpolationParams` moved out of `review_tasks` (still importable there), `from_options` with exact keys and types.
- [x] 5.3 `interpolated_depth_field_io.py`: block schema v2 and session schema v1, atomic writers, readers raising on unknown schema, version, columns, dtypes, `coordinate_space`, `units`, `sign_convention`, `contact_mode`.
- [x] 5.4 `depth_field_stage_io.interpolated_depth_field_path_for_csv`.
- [x] 5.5 `pipeline_stage.py`: the file-level task (CSV + flag appended as text, sidecar byte copy, v2 parquet, report) with the per-row assertions.
- [x] 5.6 Stage driver `code/scripts/_5_postprocessing/interpolate_contacts_on_forearm.py`, exported from `_5_postprocessing`.
- [x] 5.7 `aggregate_blocks_session.py` (Decision N): interpolated inputs, session parquet, PLY copy kept, four silent paths → raises, parquets and PLY in the up-to-date check.
- [x] 5.8 Workflow (Decision O): stage wired between RF centring and aggregation; the whole options block (minus `force_processing`) is handed to the stage (`options_param`); empty-list guard and missing-context `continue` → raises; the batch continues past a failed session, logs a summary and raises.
- [x] 5.9 DAG YAML: new task with the review YAML's option names and values; `aggregate_session` depends on it.
- [x] 5.10 Zero head (Decision P) in `interpolation_rules.nerve_recorded_span`.
- [x] 5.11 Tests: `code/tests/test_postprocess_contact_interpolation_stage.py` (40 tests).
- [x] 5.12 Idea note `docs/development/plans/ideas/viewer-contact-interpolated-stage.md` (Decision Q); plan Phase 3b note corrected (Decision R); README *In-repo usage* updated.
- [x] 5.13 Smoke on ST14-04 (details in the Phase 5 notes).

**Files Modified:** `contact_interpolation/interpolate_contact_points.py`, `interpolation_rules.py`, `review_tasks.py`, `__init__.py`, `README.md`; new `contact_interpolation/interpolation_params.py`, `interpolated_depth_field_io.py`, `pipeline_stage.py`; `postprocessing/depth_field_stage_io.py`; new `code/scripts/_5_postprocessing/interpolate_contacts_on_forearm.py`, `_5_postprocessing/__init__.py`; `code/scripts/_4_merging/aggregate_blocks_session.py`; `code/scripts/postprocess_workflow_kinect_auto.py`; `configs/postprocess_workflow_kinect_auto_dag.yaml`; new `code/tests/test_postprocess_contact_interpolation_stage.py`; new `docs/development/plans/ideas/viewer-contact-interpolated-stage.md`.

**Phase 5 notes:**
- **Byte copies use `shutil.copyfile`, not `copy2`.** `copy2` keeps the source's modification time; the copy (sidecar in the stage, PLY in `aggregate_session`) would then be older than the stage's newest input and `should_process_task` would see it as stale forever.
- **The workflow was not run in place on ST14-04.** A read-only preflight of every earlier stage's up-to-date check found `center_on_receptive_field` *would re-run*: in a passthrough session it copies its outputs with `copy2`, so they keep the PCA stage's times (block 01 CSV 17:13:01.47) while its input forearm PLY is newer (17:13:07.99). The RF stage is therefore permanently stale for the passthrough sessions (7 of 11) and re-runs on every workflow run; its re-run rewrites identical bytes with the same old times, so it does not trigger the new stage, but the stop condition of the smoke run applied. Fixed before Phase 6 by Decision T (`copyfile` in the RF passthrough).
- **ST14-04 smoke, into the scratchpad** (driver + `aggregate_session_blocks` on the real `blocks_rf_centered/` inputs, options from the shipped YAML, `scratchpad/pipeline/smoke/`): 3 blocks, 135 s for the stage (block 01 52 s single, 02 64 s multi with 83 empty-share gaps, 03 19 s single) + 10 s aggregation. Rows 73 333 / 49 400 / 34 900 (aggregated CSV 157 633); interpolated rows 27 810 / 17 754 / 24 735; v2 parquets 6.70 M / 7.71 M / 2.64 M rows (60 / 74 / 24 MB; session parquet 17.05 M rows, 159 MB; aggregated CSV 40 MB). Block 01: zero head of 4 840 rows (146 anchors, no sidecar row), NaN tail of 1 086 rows → `no_nerve_time_rows` 5 926, `no_nerve_time_anchors` 178; 16 311 sidecar rows fall in the tail and are not emitted. All checks passed: CSV text identity + flag, flag = filled rows, sidecar byte copy, v2 reader, carried metadata (`coordinate_space: pca_calibrated`, passthrough session), measured rows verbatim, `time_nerve`, block 03 filled positions and depths equal to the review harness's cells, aggregated CSV/parquet, PLY copy.
- **Size:** the interpolated parquets are ~20–25× the measured sidecars (a finger patch covers ~100–400 vertices on every filled 1 kHz row). Budget for Phase 6: ~0.16 GB per 3-block session; ST16-05 (16 blocks, 17 929 vertices) will be several GB.
- **Zero head length:** the rule requires at least two leading zeros; a single leading `0.0` is kept as a first sample (no real block has one; the synthetic test blocks do).
- The batch runner's `Failed to load config` path still logs and drops a config silently; out of Decision O's scope, not changed.

**Dependencies:** Phases 3, 3b, 3c.

### Phase 6: Recompute all checked sessions (orchestrator)
**Started:** 2026-09-23
**Completed:** 2026-09-24 (first run interrupted after 8 of 11 sessions; resumed at 3876e32, all 11 verified)
**Goal:** The 11 `valid_configs_ST*` sessions of the postprocess DAG YAML (Decision S; list unchanged) have `blocks_contact_interpolated/`, the session interpolated parquet and a refreshed aggregated CSV.

> **Decision 54 (2026-09-24): a full recompute is required.** The outputs of the run below predate the within-touch gap rule, `in_valid_touch` and `touch_id` (block parquet v2, session v1), and the new readers refuse them. Rerun `interpolate_contacts_on_forearm` with `force_processing: true` for all 11 sessions (99 blocks), then `aggregate_session`, then re-render the review videos. **Done 2026-09-24 (task 6.6):** the results table below describes the within-touch outputs; the pre-Decision 54 (touch-agnostic) totals are kept in the comparison table under it.

- [x] 6.1 Prerequisite (Decision T): the RF-passthrough copies in `center_on_receptive_field.py` use `shutil.copyfile`, so the passthrough sessions are no longer stale on every run. Test `test_rf_passthrough_outputs_are_not_older_than_inputs` (fails on the `copy2` code, passes on the fix).
- [x] 6.2 Check free disk space against the Phase 5 size estimate: F: has 722 GB free (2026-09-23); the 11 sessions need an estimated 32–39 GB (measured sidecars 0.73 GB × 20–25 for the block parquets, the same again for the session parquets, plus the CSV and sidecar copies, 1.8 GB + 0.7 GB). ST16-05 alone is 11–13 GB.
- [x] 6.3 Run `postprocess_workflow_kinect_auto.py` with the shipped DAG YAML; confirm in the log which stages ran. First run 2026-09-23 22:13 → 2026-09-24 ~04:26 (at 010dac6), stopped by Claude Code's memory-pressure reaper during ST16-05 block 12, after ST13-01, ST13-02, ST13-03, ST14-01, ST14-02, ST14-04, ST16-02, ST16-03 and ST16-05 blocks 01–11. **Resumed 2026-09-24 05:04 → 09:41 (4 h 37 min, exit 0) at 3876e32:** ST16-05 blocks 12–16 and aggregate, ST18-01 and ST18-04. In both runs every stage up to and including `center_on_receptive_field` logged up to date; only `interpolate_contacts_on_forearm` and `aggregate_session` ran, and in the resume only for the missing blocks and the three unfinished sessions.
- [x] 6.4 Check each session's reports (`gap_counts`, `no_nerve_time_*`, ST14-02 block 01 zero head of 360 rows) and read back every parquet with its reader. **All 11 sessions, 99 blocks, passed** (`scratchpad/pipeline/verify_phase6.py`, `verify_<sid>.json`, re-run for all 11 after the resume). ST14-02 block 01: span rows 360–71 953 of 73 100, so the head is 360 rows and the tail 1 146 (`no_nerve_time_rows` 1 506, anchors 45).
- [x] 6.6 Decision 54 recompute. `interpolate_contacts_on_forearm` with `force_processing: true` (scratch copy of the shipped DAG YAML, that one line changed; `scratchpad/final/postprocess_force_interp.yaml`) at 23f4382, 2026-09-24 10:10 → 13:40 (3 h 30 min wall, 3.32 h of stage `runtime_s`, exit 0), log `scratchpad/final/recompute.log`. The guarded read-only preflight (`preflight_all.py`, copy in `scratchpad/final/`) found every stage through `center_on_receptive_field` up to date in all 11 sessions, and the log confirms it (11 × forearm source, ICP, dedup, PCA, RF centring; 99 × projection up to date); `interpolate_contacts_on_forearm` ran for 99/99 blocks and `aggregate_session` for 11/11. **All 11 sessions, 99 blocks, passed** `scratchpad/final/verify_final.py` (0 failures). Then the max-speed review videos of all 11 sessions were re-rendered from the new outputs (see Phase 6 notes).
- [ ] 6.5 Tick the Phase 6 success criterion; move the plan to `completed/` when Basil accepts.

**Phase 6 notes:**
- **Read-only preflight (2026-09-23)** of every up-to-date check with the workflow's own path construction (`scratchpad/pipeline/preflight_all.py`): `fetch_forearm_of_reference`, `apply_icp_registration`, `deduplicate_xy`, `project_contacts_onto_forearm` and `calibrate_pca_xyz` are up to date in all 11 sessions; `interpolate_contacts_on_forearm` runs for all 99 blocks (no outputs yet); `aggregate_session` runs for all 11.
- **The RF passthrough outputs were rewritten once, on 2026-09-23 22:06–22:08,** by a first version of the preflight whose patch of `should_process_task` missed the stage modules (the `_5_postprocessing` package rebinds the module names to the functions). For the 7 `no_cluster_found` sessions the real check returned stale and the stage ran with the Decision T code: 60 block CSVs, 60 sidecars, 7 forearm PLYs and 7 `rf_center_origin.json` were rewritten, byte-identical to their `blocks_pca_calibrated/` / `forearm_pca_calibrated/` sources (checked). This is the one re-run Decision T predicts; `center_on_receptive_field` is now up to date in all 11 sessions. Side effect: the review harness's ST13-01 outputs (`contact_interpolation_review/`, finished 21:41) now have older mtimes than their `blocks_rf_centered/` inputs, so a later review run re-interpolates and re-renders ST13-01 unless its outputs are kept deliberately.

- **Phase 6 run (2026-09-23 22:13 → 2026-09-24 ~04:26, 6 h 13 min, interrupted).** The command was `postprocess_workflow_kinect_auto.py --dag-config configs/postprocess_workflow_kinect_auto_dag.yaml` at 010dac6, with the log at `scratchpad/pipeline/phase6_run.log`. Guard A was re-checked just before the run with the read-only preflight (every stage patched through `sys.modules`, `clean_task_outputs` raising): all 11 sessions were up to date through `center_on_receptive_field`, `interpolate_contacts_on_forearm` would run for 99/99 blocks, and `aggregate_session` would run after it. The harness killed the run for low system memory right after ST16-05 block 12 (5.15 M sidecar rows, 2 623 gaps, 84 810 filled rows) had logged its gap counts, before its outputs were written. Blocks 12–16 have no output files and no `.partial` left behind. The ST16-05, ST18-01 and ST18-04 aggregated CSVs are still the 2026-08-19 ones, from before interpolation. A re-run skips everything already written and resumes at ST16-05 block 12. That block and ST18-01 (the largest sidecars) are the likely memory peaks: for comparison, block 04 took 47 min and produced 115 M parquet rows.
- **Max-speed review video set (Decision 54 outputs, 2026-09-24 13:44 → 14:59, exit 0).** `contact_interpolation_review.py` with a scratch copy of the review YAML at 23f4382 (`scratchpad/final/review_max_11sessions.yaml`: `source: pipeline_stage`, `touch_filter.speed: session_max`, the 11 `valid_configs_*` sessions, `interpolate_contacts` disabled, render `depends_on: []` and `force_processing: true`): **11 sessions, 99 blocks → 26 videos (73 blocks skipped with `skip_reason` "no touch at session max speed"), 2 118 touches, 79.0 min, 2.01 GB.** Session max speeds: 24 cm/s (ST13-01, ST13-03, ST14-02, ST16-02, ST16-05, ST18-01), 18 cm/s (ST13-02, ST14-01, ST14-04, ST18-04), 9 cm/s (ST16-03). Every video opens (first and last frame), its duration matches the index, its chapters CSV exists, and it is newer than the recompute; the 84 full-block review files are unchanged (`scratchpad/final/verify_max11.py`). Peak RSS 1.81 GB. The earlier 9-session max-speed render (from the pre-Decision 54 outputs) was stopped at ST16-05 block 11 and superseded; its partial block-11 mp4 was moved to `scratchpad/final/partial/`.
- **Verification** (`verify_phase6.py`, read-only), per block:
  - The CSV equals the input line by line, plus `,<flag>`, and its columns are the input's plus `contact_points_is_interpolated`.
  - The `contact_points` column has the same SHA-256 as the input, and the row count equals `blocks_rf_centered`.
  - The sidecar is byte-identical to the input's.
  - The v2 parquet reads back through `read_block_depth_field`. Its filled rows are exactly the flagged rows. Its measured and filled counts and its `gap_counts` metadata equal the report's.

  Per session:
  - The aggregated CSV rows and flag sum equal the blocks' sums.
  - The session parquet row count equals the sum of the block parquets. It reads back with `read_session_depth_field` at ≤ 60 M rows; above that, the reader's metadata, column and dtype checks run batch by batch, because a pandas load of 250 M+ rows does not fit in RAM.
  - The PLY copy is byte-identical to `forearm_rf_centered/`.

  Every check passed for every session and block of the pre-Decision 54 outputs.
- **Results (Decision 54 recompute, `touch_scope: within_touch`, 2026-09-24 at 23f4382).** Gap reasons are onset / offset / frame_skip / no_contact; `touch_boundary` (Decision 54) is listed on its own. Block parquet GB is the total of the block parquets. Runtime is the total of the reports' `runtime_s`. Block parquet schema v3, session schema v2 (checked on all 99 + 11 files; no older version remains).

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

  **Comparison with the pre-Decision 54 (touch-agnostic) outputs** (the Phase 6 run and resume at 010dac6 / 3876e32: 3 661 877 rows interpolated, 113 254 gaps filled over 11 sessions). onset, offset, frame_skip, no_contact and `no_nerve_time_*` are unchanged in every session; in every session the earlier filled count equals filled + `touch_boundary`, so no gap is filled now that was not filled before.

| Session | rows interpolated before → after | change | gaps filled before → after | touch_boundary | before = after + touch_boundary | parquet rows before → after | block parquet GB before → after | runtime before → after |
|---|---|---|---|---|---|---|---|---|
| ST13-01 | 206 088 → 162 496 | -21.2 % | 6 374 → 5 026 | 1 348 | yes | 24 990 875 → 21 089 388 | 0.24 → 0.21 | 4.4 → 3.2 min |
| ST13-02 | 233 122 → 221 383 | -5.0 % | 7 210 → 6 847 | 363 | yes | 42 200 739 → 40 753 246 | 0.38 → 0.37 | 6.9 → 4.6 min |
| ST13-03 | 298 512 → 257 963 | -13.6 % | 9 232 → 7 978 | 1 254 | yes | 76 075 890 → 62 813 102 | 0.69 → 0.57 | 12.0 → 7.9 min |
| ST14-01 | 243 951 → 200 368 | -17.9 % | 7 545 → 6 197 | 1 348 | yes | 77 656 540 → 63 274 856 | 0.71 → 0.57 | 14.1 → 11.5 min |
| ST14-02 | 317 224 → 216 796 | -31.7 % | 9 811 → 6 705 | 3 106 | yes | 154 723 575 → 67 000 784 | 1.47 → 0.63 | 35.4 → 22.6 min |
| ST14-04 | 70 299 → 53 837 | -23.4 % | 2 174 → 1 665 | 509 | yes | 17 052 063 → 11 451 882 | 0.16 → 0.11 | 3.1 → 1.6 min |
| ST16-02 | 469 630 → 421 299 | -10.3 % | 14 525 → 13 030 | 1 495 | yes | 249 462 662 → 230 834 279 | 2.30 → 2.12 | 57.0 → 35.2 min |
| ST16-03 | 130 500 → 126 844 | -2.8 % | 4 036 → 3 923 | 113 | yes | 36 012 775 → 35 514 188 | 0.33 → 0.32 | 6.0 → 4.0 min |
| ST16-05 | 736 663 → 552 321 | -25.0 % | 22 783 → 17 082 | 5 701 | yes | 565 244 558 → 341 003 005 | 5.64 → 3.31 | 239.4 → 77.1 min |
| ST18-01 | 783 327 → 553 406 | -29.4 % | 24 227 → 17 116 | 7 111 | yes | 155 161 148 → 123 770 186 | 1.35 → 1.08 | 145.2 → 25.5 min |
| ST18-04 | 172 561 → 152 393 | -11.7 % | 5 337 → 4 713 | 624 | yes | 54 298 905 → 49 638 435 | 0.50 → 0.45 | 6.5 → 5.9 min |
| **Total (11)** | **3 661 877 → 2 919 106** | **-20.3 %** | **113 254 → 90 282** | **22 972** | **yes** | **1 452 879 730 → 1 047 143 351** | **13.76 → 9.75** | **8.83 → 3.32 h** |

  Verification (`scratchpad/final/verify_final.py`, read-only; adapted from `verify_phase6.py`; block parquets streamed row group by row group, session parquets batch by batch): every earlier check, plus: the CSV equals the input line by line with `,<flag>,<in_valid_touch>` appended; `in_valid_touch` equals `single_touch_id` carried forward (0 before the first anchor) on every row; no interpolated row has `in_valid_touch` 0; every parquet entry's `touch_id` equals its row's `in_valid_touch` and no filled entry has `touch_id` 0; the report's `n_rows_in_valid_touch` and `touch_scope: within_touch`; `gap_counts` (report, parquet metadata, session `blocks` metadata) holds `touch_boundary`; the session parquet's per-block entries, filled entries and `touch_id` sum equal the block parquets'; the aggregated CSV's `in_valid_touch` > 0 count equals the blocks'; `blocks_contact_interpolated/` holds exactly the 4 × 99 expected files, all newer than the recompute start.

  The recompute log has 37 WARNINGs, all the Decision J/P "rows without a nerve time" message (the same 37 blocks as the pre-Decision 54 run and resume), and no error, traceback or FAILED stage. Memory (psutil RSS, `scratchpad/final/recompute_mem.log`): peak **3.47 GB** (12:51, ST16-05); system available RAM never below 17.3 GB (13:25, with other work on the machine). The monitor itself crashed at ~10:36 (a psutil `OSError` outside its try) and was restarted at 11:11, so 10:36–11:11 (end of ST14-01 to ST16-02 block 03) has no sample.

  **Pre-Decision 54 notes** (the run below, touch-agnostic outputs, now replaced):

  Pre-Decision 54: ST14-04 equals the smoke run (157 633 aggregated rows, 17.05 M parquet rows). `frame_skip` is 0 in every block. The 32 WARNINGs in the log are all the Decision J/P "rows without a nerve time" message, one per block with a head or tail (ST13-01 1, ST13-02 4, ST13-03 6, ST14-01 6, ST14-02 2, ST14-04 3, ST16-02 7, ST16-03 2, ST16-05 1). There is no other warning, error or traceback.
  The resume log (`scratchpad/pipeline/phase6_resume.log`) has 5 more, the same message (ST18-01 blocks 02 and 12; ST18-04 blocks 01, 02, 03), so 37 over the whole of Phase 6; ST16-05 blocks 12–16 have none. No traceback, no FAILED stage, exit code 0. ST18-01 has no blocks 09–10 and ST18-04 no block 04 among the resolved block configs (16 and 7 blocks, as in the preflight).
- **Resume run (2026-09-24 05:04 → 09:41, 4 h 37 min, at 3876e32).** Same command and YAML, log `scratchpad/pipeline/phase6_resume.log`. Guard A was re-checked just before with the read-only preflight (module names unchanged by Decision U; `scratchpad/pipeline/preflight_all.py`): every stage through `center_on_receptive_field` up to date in all 11 sessions; `interpolate_contacts_on_forearm` would run for ST16-05 blocks 12–16, ST18-01 16/16 and ST18-04 7/7 only (the 83 finished blocks skip); `aggregate_session` would run for ST16-05, ST18-01 and ST18-04 and skip for the 8 finished sessions. The log matches: the 8 finished sessions logged `aggregated outputs up to date`. A size + mtime snapshot of every file in `blocks_contact_interpolated/` and the session folders, before and after, shows no file of the 8 finished sessions or of ST16-05 blocks 01–11 rewritten; the only changed files are the three sessions' aggregated CSV and PLY copy. ST16-05 block 12 alone took 101 min (6 084 s; 5.15 M measured + 135.5 M filled rows).
  - **Memory (psutil RSS of the workflow process, sampled every 60 s, `phase6_resume_mem.log`; blocks shorter than 60 s have no sample).** Peak per block: ST16-05 block 12 **4.45 GB** (transient, 06:03–06:28, 7 samples above 3.5 GB; RSS 2.7–3.0 GB before and after), blocks 14/15/16 2.59 / 2.31 / 2.93 GB, aggregate 1.48 GB; ST18-01 blocks 0.79–2.17 GB (block 14: 2.17 GB), aggregate 1.53 GB; ST18-04 blocks 1.09–1.67 GB, aggregate 1.26 GB. System available RAM never fell below 32 GB. The block 12 peak is above the ≤ 3.5 GB estimate of Decision U by ~1 GB but did not grow with the block; the 60 s sampling can miss shorter spikes, so the true peak may be higher. No temporary Arrow spill file was left in %TEMP%.
  - **Concurrent commits.** During the run, other work committed five review-harness commits on this branch (2d233b8 → 60ad557, 07:26–09:19) and left uncommitted edits in `contact_interpolation/` (09:49–09:51). None touches the workflow, the stage, `aggregate_blocks_session.py` or the DAG YAML; the committed `interpolated_depth_field_io.py` change is additive (`iter_block_row_groups`). The workflow process imported its modules at 05:04, and the verification (09:42) imported the committed io module, before the uncommitted edits.
- **Disk.** The new stage outputs are 17.6 GB: 11.3 GB in `blocks_contact_interpolated/` and 6.3 GB of session parquets. F: free space fell by 30.9 GB, of which 13.7 GB is the concurrent review render of ST16-05 (`contact_interpolation_review/`, finished 03:54). The session parquet is about 1.0× the total of its blocks, as estimated. For the 8 complete sessions, the block parquets are 6.28 GB against 0.295 GB of measured sidecars, or 21×, which is inside the 20–25× estimate. **After the resume (all 11):** the stage outputs are 30.1 GB: 16.3 GB in `blocks_contact_interpolated/` (13.76 GB of block parquets) and 13.8 GB of session parquets, inside the 32–39 GB estimate; ST16-05 alone is 12.0 GB (estimate 11–13 GB). F: has 625 GB free.
- **Memory fix before the resume (Decision U, 2026-09-24).** Measured with psutil RSS sampling at 20 ms, on real blocks run into the scratchpad (`scratchpad/measure_block.py`, `verify_block.py`, `probe_block.py`). "Above baseline" is measured after the surface model is built (baseline 0.34 GB).

  | block | parquet rows | before: peak above baseline | after: peak above baseline |
  |---|---|---|---|
  | ST16-05 block 07 | 5.69 M | 2.73 GB (check_table_matches_cells) | 1.41 GB |
  | ST14-04 block 02 (whole hand) | 7.71 M | 2.94 GB (check_table_matches_cells) | 1.04 GB |
  | ST16-05 block 12 (probe, first 10 chunks = 20.4 M rows, then stopped; nothing written) | — | killed at ~140–160 M rows | 2.82 GB; RSS between chunks flat at 2.56–2.59 GB from chunk 2 on (geodesic cache full, 6 000 slots) |

  Before: ~380–480 B per parquet row, so block 12 (~5.15 M sidecar rows × 26–30 filled/measured ratio → ~140–160 M rows) needed about 55–75 GB on a 64 GB machine. After: the peak no longer grows with the block. It is made of constants (CSV frame, sidecar, parsed anchors, the geodesic cache of ≤ 1.3 GB at 17 929 vertices) plus one chunk (~0.6 GB). The estimate for the whole of block 12 is ≤ 3.5 GB, adding the transient 0.6 GB of the CSV text copy. For ST18-01 (1 094 vertices, cache ≈ 14 MB; largest sidecar block 14, 4.77 M rows) the estimate is ≤ 3 GB. Aggregation: ST14-04 session parquet 1.63 GB → 0.69 GB (bounded by a 2 M-row batch, versus ~210 B per row of the largest block before, so ~30 GB for ST16-05). The streamed session CSV of ST16-05 blocks 01–11 peaked at 0.23 GB.
- **Identity checks (Decision U).**
  - Stage re-run on finished real blocks into the scratchpad: ST14-04 block 03 (chunk 50 000, ~53 chunks), ST14-04 block 02 (whole hand, default chunk) and ST16-05 block 07. For each, the interpolated parquet is **byte-identical** to the Phase 6 output, and `Table.equals(check_metadata=True)` holds with the same schema metadata and row groups. The CSV and sidecar are byte-identical, and the report equals the old one except `created`, `runtime_s` and `outputs`.
  - `aggregate_session` on ST14-04 into the scratchpad: the CSV is byte-identical and the session parquet `Table.equals` the existing one with metadata (18 row groups each). The PLY is byte-identical.
  - Streamed CSV versus the old `pd.concat` CSV on ST16-05 blocks 01–11 (944 397 rows; dtypes bool, float64, int64, object): byte-identical.
  - The HEAD session writer and the new one give equal ST14-04 session parquets.

**Dependencies:** Phase 5.

---

## Testing Plan

### Unit Tests (`code/tests/test_contact_interpolation.py`, synthetic fixtures, no real data)
*Ticked 2026-09-24: each item below has passing tests (full suite 1 017 passed, 7 skipped), e.g. `test_flat_strip_morph_follows_the_geodesic`, `test_the_four_gap_reasons_are_left_empty_and_counted`, `test_unreachable_geodesic_raises`, `test_vertex_count_mismatch_and_missing_key_raise`, `test_parser_matches_the_pipeline_parser_on_well_formed_cells` (runs, not skipped), `test_patch_split_keeps_each_finger_on_its_own_side`, `test_review_tasks_end_to_end_on_a_synthetic_session` (mp4 frame count via `cv2.VideoCapture`), `test_single_anchor_touch_is_left_unfilled`, `test_auto_mode_detects_a_whole_hand_block_as_multi`, `test_single_forearm_session_stage_paths_resolve`. Manual Verification stays with Basil.*

- [x] **Flat strip:** a regular grid of vertices and a single contact moving from vertex A to vertex B across a 33-row gap. The interpolated points lie on the geodesic, move monotonically, and land exactly on A at t=0 and B at t=1.
- [x] **Anchor rows** equal the input strings exactly, and `contact_points_is_interpolated` is False on anchors and True only inside interpolable gaps.
- [x] **Touches and chapters:**
  - A touch with two different `speed_metadata` values, or a missing label, raises.
  - A block filename without `block-order-NN` raises.
  - Output names: `tap` + `one finger tip` → `block-order-01_tap_1-finger_review.mp4` / `_chapters.csv`; an unmapped value raises; a block mixing gestures or contact sizes raises; a malformed `filename_labels` option (missing map, unknown key, slug with a space) raises; the shipped YAML's mapping loads.
  - Anchor rows between touches are labelled "no touch".
  - The chapters table places each touch at the video frames of its first and last anchor.
  - Patch colours follow a moving patch between frames.
- [x] **Gap reasons:** onset (the previous anchor is empty), offset, frame skip (Δframe = 2) and no contact are each left unfilled and counted correctly.
- [x] **Fail-fast raises:**
  - a malformed triplet raises `ValueError`
  - a non-string cell raises
  - disconnected graph components (unreachable geodesic) raise
  - a PLY/parquet vertex-count mismatch raises
  - a point further than 15 mm off the surface raises
- [x] **Parser parity:** Haonan's parser and `csv_spatial_transformer.parse_contact_points` agree on shared fixture strings. The test uses `importorskip` if the heavy import is stubbed.
- [x] **Patch split:** two contact patches merging into one keep separate matching, so no point jumps across the gap between the patches.

### Integration Tests
- [x] A synthetic session folder under `tmp_path` in the `rf_centered` layout. The review script's task functions produce the CSV, the JSON report and one mp4. The mp4 frame count equals the expected number of sampled rows, checked with `cv2.VideoCapture`.

### Manual Verification (Basil)
- [ ] For each session, watch the block videos, using the chapters CSVs to jump to the 9 and 24 cm/s touches. Record `verdict` and `notes` in `review_index.csv`. What to judge:
  - Tap cells: the onset and offset are not smeared. Gaps next to an empty frame must stay unfilled.
  - Stroke cells: the contacts glide along the arm instead of stepping.
  - Whole-hand cells: each finger patch keeps its own colour, and no points cross the skin between fingers.
  - 24 cm/s cells: the largest jumps between frames, and therefore the hardest test of geodesic paths.
- [ ] At every anchor, both panels show the same frame. This confirms the anchors are not modified.
- [ ] With `include_rgb: true`, the RGB frame matches the touch being shown.

### Edge Cases
- [x] Single-frame touches (one anchor) are left unfilled.
- [x] Whole-hand multi-patch blocks, where `contact_mode` is detected as `multi`.
- [x] A session with a single forearm, where ICP is skipped: the stage paths still resolve.

---

## Documentation Plan

- [ ] `CLAUDE.md`: the authorship exception (Phase 1.8); `contact_interpolation` added to the `postprocessing/` description. *Not ticked:* `CLAUDE.md` is gitignored, so neither part can be checked from the repository; the tracked record of the exception is the changelog plus the message of merge `2c40be8`.
- [x] `code/src/postprocessing/contact_interpolation/README.md`: keep Haonan's text and append a section, *In-repo usage*, covering the review workflow, the source stages and the adapted rules.
- [x] `docs/changelogs/contact-interpolation-import.md`: what was imported, from which commit, what was removed and why, and how to check that Haonan's branch is intact.
- [x] A knowledge-base note, `note-importing-collaborator-history.md`: the filter-repo + unrelated-histories recipe and the authorship exception (reusable for the other `dev-haonan-*` branches).

---

## Rollback Plan

1. **Before merging into `dev`:** delete `feature/contact-interpolation`. Nothing else in the repository has changed, and Haonan's branch was never touched.
2. **After merging into `dev`:** `git revert -m 1 <merge-into-dev>`. The files are removed, and the history stays as an unreachable-looking side branch, which is harmless.
3. **Data:** the review outputs sit only under `3_merged/<session>/contact_interpolation_review/`. From Phase 6, the pipeline stage writes `3_merged/<session>/blocks_contact_interpolated/` and `<session>_semicontrolled_aggregated_contact_depth_field_interpolated.parquet`, and rewrites the aggregated CSV (now with the flag column) and the PLY copy. Rollback: delete those, revert the code, and re-run `aggregate_session` with `force_processing: true`. No earlier stage folder is written.

---

## Risks and Mitigations

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| filter-repo accidentally run in the working repo | Low | High | Run only in a scratchpad clone with its `origin` removed; filter-repo refuses non-fresh clones without `--force`, and `--force` is never passed |
| A push touches Haonan's branch | Low | High | Nothing is pushed in this plan; the ref check in 1.7 compares against the baseline |
| All-pairs geodesic matrices are too large for denser PLYs (ST16-05 `rf_centered`: 17 929 vertices, ~4 GB) | Occurred | Med | Resolved (Decision C): on-demand single-source Dijkstra with an LRU cache bounded by the YAML option `geodesic_cache_sources`; identical to all-pairs (unit test). No `max_vertices` limit needed |
| Whole-block videos are long (~19 min per ~105 s block at 11× slower) | High | Low | Chapters CSV per block to jump to a touch; slow motion stays configurable |
| The OpenCV point renderer is hard to read by eye | Med | Low | Deferred PyVista alternative; judged after the first 3-session run |
| The interpolated CSVs are 33× denser than anchors only and slow to parse | Med | Low | Bulk-parse pattern from the knowledge base; the review parses only the sampled touches |
| Imported commits break `dev` tests | Low | Med | The imported files have no side effects at import and no tests; run `pytest` after the merge commit |

---

## Resolved Inputs

- **Sessions:** 2022-06-14_ST13-01 (4 merged blocks, 576 touches) and 2022-06-17_ST16-05 (16 merged blocks, 1983 touches). Both have complete `blocks_rf_centered/` (CSV + parquet per block) and `forearm_rf_centered/<session>_forearm.ply`.
- **Data root:** `F:\OneDrive - Linköpings universitet\_Teams\Social touch Kinect MNG\02_data\semi-controlled`, resolved by `path_tools.get_project_data_root()`.
- **Primary RGB MP4s** exist for every merged block: `1_primary/kinect/<s>/block-order-NN/<s>_semicontrolled_block-orderNN_kinect.mp4` (folder name has a hyphen, filename does not).

## Decisions (Basil, 2026-09-23)

- **RGB panel on:** `include_rgb: true` in the shipped review YAML. Each video has three panels: held original | interpolated | Kinect RGB frame. The RGB MP4 is read with `VideoMP4Manager`, and the script raises if the MP4 for a selected block is missing.
- **A. Empty nearest-cluster share → single nearest vertex** (reverses the Phase 2 raise at `surface_morph.py:365-366`). Haonan's rule is restored as a second documented exception at the call-site of `nearest_share`: it occurs in ~29% of the whole-hand gaps of ST13-01 block 02, so it is a normal data situation, not an error. It is not silent: gaps that used it are counted as `empty_share_single_vertex` (a subset of `interpolated`) in `GapReasonCounts`, the log and each `interpolation_report.json`. Leaving such gaps unfilled is kept as a potential upgrade: `docs/development/plans/ideas/empty-share-leave-unfilled.md`.
- **B. Idea note** `empty-share-leave-unfilled.md` records the alternative (new gap reason `empty_share`), to decide after the visual review.
- **C. On-demand geodesics.** All-pairs precomputation is replaced by `GeodesicCache`: `scipy.sparse.csgraph.dijkstra(indices=…, return_predecessors=True)` for the source vertices actually needed, cached in a bounded LRU (`geodesic_cache_sources`, 6000 rows ≈ 1.3 GB at 17 929 vertices). Values are identical to all-pairs (`test_geodesic_cache_matches_all_pairs`). The `max_vertices` limit is dropped.
- ~~**One video per condition:** `n_touches_per_cell: 1`~~ — superseded by Decision D (it was misread as one touch per cell).
- **D. One video per block** (Basil, 2026-09-23, after the first sample). Each video covers the whole block (first to last anchor: every touch, speed and force); the header shows the current touch or "no touch". 4 videos for ST13-01, 16 for ST16-05, at `videos/<block>_review.mp4`, each with `videos/<block>_chapters.csv` (one row per touch, start/end in the video). `review_index.csv` has one row per block. Stratified selection and its options are removed; the label-consistency checks and the reviewer protection stay.
- **E. Camera from the RF viewer settings** (Basil, 2026-09-23). Asked: project the point panels with the camera stored by the RF viewers (position, focal point, view-up, view angle), loaded from its source. It was blocked: the store is `rf_camera_settings.json`, written by the analysis repository's `spatial_set_camera` task to `<data>/4_analysed/spatial_set_camera/` (`camera_position`, `focal_point`, `up_vector` per session; `view_angle` not stored); no such file exists in the data root (or under F:\GitHub, D:\, Documents), and this repository's `forearm_stage_inspector` keeps its per-session camera in memory only. Reading an analysis-stage output from postprocessing would also invert the stage boundary. ~~Resolved (Basil, 2026-09-23): the current angle is accepted (`view_elev_deg: 22`, `view_azim_deg: -58`).~~ Superseded by Decision K (per-session `auto_pca` camera); the RF-camera task stays removed from Phase 3.

- **F. Harden the depth-field tool** (Basil, 2026-09-23). `interpolate_depth_field.py` moves from Out of Scope into scope (In Scope item 7, Phase 3b). It is hardened to the standard of `interpolate_contact_points.py` as a standalone tool only. The review video does not use it: depth for the video is carried through the contact morph in a later step. Default aggregation stays `min` (deepest), consistent with the depth-field viewer. The whole-hand vertex-set discrepancy with the contact tool (~3% of rows) is documented, not fixed.

- **G. Depth through the contact morph** (Basil, 2026-09-23). The review video colours contacts by depth, so depth is carried through the contact interpolation itself (not taken from the depth-field tool): measured depths are joined to the anchor points by order (count and `vertex_id` asserted), blended linearly along each geodesic path, and the deepest kept where contacts share a vertex. Contacts are filled with inferno by penetration on a fixed per-block range, finger identity is shown as patch rings, and a colour bar shows the range. The display convention (penetration = `-signed_depth_mm`, inferno, per-block range, deepest wins) is the depth-field viewers'. `colour_by: depth | patch` is required in the YAML; `depth` is shipped.
- **H. Forearm in its real colours** (Basil, 2026-09-23). The forearm cloud is drawn in the per-vertex colours of the `rf_centered` PLY (same file as the vertices, so aligned with `vertex_id`), faded 40 % towards white for legibility (Phase 3c notes).

- **I. Filename labels** (Basil, 2026-09-23). The review video and chapters file names carry the block's touch characteristics: `<block>_<gesture>_<contact size>_review.mp4` / `_chapters.csv`, e.g. `block-order-01_tap_1-finger_review.mp4`. The slugs are not hardcoded: the required YAML option `render_review_videos.options.filename_labels` maps `type_metadata` (`tap: tap`, `stroke: stroke`) and `contact_area_metadata` (`one finger tip: 1-finger`, `whole hand: whole-hand`). An unmapped value raises; a block whose touches hold more than one gesture or contact size raises (blocks are homogeneous in ST13-01 and ST16-05). Slugs must match `[A-Za-z0-9][A-Za-z0-9-]*`. `review_index.csv` `video_path` and the `should_process_task` output paths use the new names. Supersedes the `videos/<block>_review.mp4` naming of Decision D.

- **J. Rows without a nerve time are skipped and counted** (Basil, 2026-09-23). Found by the full run: ST13-01 block 04 has its last 799 of 44 033 rows (43 234–44 032) with `time_nerve` = NaN (the Kinect recording outlasts the nerve recording), and its last anchor (row 44 000) lies there, so `render_block_review` raised "time does not increase over the block (nan s)".
  - Rows with no nerve time lie outside the *nerve-recorded span* (Definitions). They are neither interpolated nor rendered. Anchors among them are excluded from the anchor set, so no gap is formed across or into them.
  - Such rows are allowed only as a contiguous head and/or tail. A hole between timed rows raises (not a defined case), as does an infinite time or a block with no timed row. All other fail-fast checks stay (e.g. time must increase over the rendered span).
  - The interpolated CSV keeps the input's row count. Excluded rows get NaN `contact_points_interpolated` and `contact_depths_interpolated`, and `contact_points_is_interpolated` False, like other unfilled rows. Their depth-field rows are dropped before the depth join.
  - Counted in `GapReasonCounts` (so in each `interpolation_report.json` `gap_counts`, the session totals, and the depth-field tool's parquet metadata) as `no_nerve_time_rows` and `no_nerve_time_anchors` (Kinect frames dropped), and logged as a warning with the span and the dropped frame range.
  - The review video covers only the span (first to last anchor inside it). A touch wholly outside it is omitted from the header and chapters, a touch partly outside it is truncated to its anchors inside (its `video_end` matches); both are counted in the log (`review_touches.clip_touches_to_anchor_rows`). The colour range is still the whole block's parquet range (it can only be wider than needed).
  - One rule in `interpolation_rules.py` (`clip_anchors_to_nerve_span`), used by `interpolate_contact_column` (new required `times` argument), `interpolate_depth_table` and `review_tasks.render_block_video`. The depth-field tool needs it: its output carries `time_nerve` per row and raised on a non-finite time, which the contacting tail anchors of these blocks would hit.
  - Pre-check of the 20 source CSVs (read-only, `time_nerve` and `frame_index` only): two blocks have a NaN tail, none a head or a mid-block hole, and time increases strictly over the timed rows of all 20. ST13-01 block 04: 799 tail rows, 23 anchors (frames 1298–1320, 7 with contacts, none in a touch). ST16-05 block 10: 553 tail rows (79 747–80 299), 16 anchors (frames 2393–2408, 11 with contacts, none in a touch). No touch is omitted or truncated in either.
  - Re-run: the ST13-01 block 04 interpolated CSV and report written by the full run predate this rule (tail anchors included, no `no_nerve_time_*` counts) and `should_process_task` does not see the code change; delete them (or force `interpolate_contacts`) before resuming. ST16-05 block 10 had not been interpolated yet.

- **K. Per-session camera from the forearm geometry** (orchestrator, under Basil's standing authorisation, 2026-09-23; replaces "camera resolved: current angle accepted" of Decision E). One fixed `view_elev_deg: 22` / `view_azim_deg: -58` suited 2022-06-14_ST13-01 but not 2022-06-17_ST16-05: the forearm sits differently in each session's `rf_centered` space (ST13-01's is really `pca_calibrated`, passed through by RF centring; ST16-05's PLY has 17 929 vertices vs 1 807, and its outline includes the hand). The camera is now computed once per session and passed to the renderer, which applies it without knowing its source.
  - `auto_pca` (`review_camera.auto_pca_camera`, a pure function of the forearm vertices and the contact points): PCA of the vertices about their centroid. Viewing direction = least-variance axis (the normal of the roughly flat skin patch), so the camera looks straight down onto the skin; image horizontal = largest-variance (long) axis; image up = second axis, with the sign that makes the rotation proper (`up = right × forward`, never a mirror image).
  - Normal sign: the camera sits on the side of `mean(contact − centroid) · normal`. The PLYs carry no vertex normals (x, y, z, red, green, blue only), so the mean vertex normal is not available; the scanned skin patch is convex towards the Kinect and the toucher, and the contacts land on its crown.
  - Long-axis sign: the contact centroid lies on the right half of the image. Chosen over matching the RGB layout because the `rf_centered` space carries no Kinect-camera pose to match; it needs nothing beyond the camera's own inputs and keeps a session's orientation the same for all its blocks.
  - Contacts: the distinct measured contact positions of all the session's blocks (`review_tasks.read_contact_positions`, de-duplicated so memory stays bounded by the vertex count; ~50 s for the 16 ST16-05 blocks). An exact tie in either sign, coincident principal variances, or a session without contacts raises.
  - Framing: the panel keeps the whole forearm in frame with the 5 % margin as before, now centred on both screen axes (it was anchored bottom-left).
  - YAML: `render_review_videos.options.camera: {mode: auto_pca, overrides: {}}` is required and shipped for every session; `view_elev_deg` / `view_azim_deg` are removed. `overrides: {<session_id>: {elev_deg: .., azim_deg: ..}}` gives a session the pre-K elevation/azimuth camera (`camera_from_elev_azim`). An unknown mode or key raises; an override naming a session outside the run is logged as a warning.
  - Before/after check (single frames of one INTERPOLATED row inside a touch, scratchpad `review-frames/cam_<session>_<old|auto>.png`): ST13-01 block 01 — `auto_pca` shows the forearm from above across the panel width, the contact patch round instead of smeared; at least as readable as the old view, so no override. ST16-05 block 02 — the old view showed an oblique, foreshortened sliver; `auto_pca` shows the skin surface facing the viewer and filling the panel. Both sessions ship `auto_pca`, `overrides: {}`. Noted: in ST16-05 the hand end lies on the left of the panel while the RGB shows it on the right (a 180° turn, not a mirror); the rule does not try to match the RGB.
  - Idempotency: the render task's up-to-date check does not see a camera change; set `force_processing: true` on `render_review_videos` (or delete the videos) to re-render existing ones with the new camera.

- **L. Pipeline stage** (Basil, 2026-09-23). New task `interpolate_contacts_on_forearm` between `center_on_receptive_field` and `aggregate_session`, in both the Python stage list and the DAG YAML; `depends_on: [center_on_receptive_field]`; options `force_processing: false` plus the review YAML's interpolation options with the same names and values (`k_neighbours`, `cluster_eps_mm`, `min_cluster_size`, `contact_mode`, `precision_decimals`, `max_surface_distance_mm`, `geodesic_cache_sources`), all required, no code defaults. `aggregate_session` depends on it. Inputs: `blocks_rf_centered/` CSV + sidecar and `forearm_rf_centered/<sid>_forearm.ply`; output folder `blocks_contact_interpolated/`; no new forearm folder.
- **M. Per-block outputs** (Basil, 2026-09-23). (1) The CSV under its input name, identical except one added column `contact_points_is_interpolated`; `contact_points` never overwritten; no string point or depth column. (2) The measured sidecar as a byte copy under its name. (3) `<...>_contact_depth_field_interpolated_pca-xyz.parquet`, schema `contact_depth_field_interpolated` v2 (`row` int32, `time_nerve` float64, `x/y/z` float32, `signed_depth_mm` float64, `vertex_id` int32, `is_measured` bool): measured rows = the sidecar's rows of that frame verbatim, in order, duplicates included, `row` = anchor CSV row; filled rows unique `(row, vertex)` with vertex coordinates and deepest-wins blended depth; rows excluded by the nerve-span rule not emitted; metadata carried without restamping plus `schema`, `schema_version=2`, `source_schema_version`, `gap_counts`, `contact_mode`, `param_*`, `source_commit=e4c2649`, `merged_csv`; a matching reader raising on unknown values; atomic write. (4) `<...>_interpolation_report.json`. The parquet is built from the contact morph itself (long-form table), the review string cells are derived from the same table, and CSV/parquet consistency is asserted per row. Haonan's `interpolate_depth_field.py` is not used by the pipeline.
- **N. aggregate_session** (Basil, 2026-09-23). Reads `blocks_contact_interpolated/` CSVs; also writes `<sid>_semicontrolled_aggregated_contact_depth_field_interpolated.parquet` (blocks concatenated, `block_order_id` as in the CSV, `source_block_file`, `row` per block; metadata lists blocks and per-block gap counts); keeps the PLY copy; parquets and PLY in the up-to-date check; the four silent paths raise.
- **O. Workflow fixes** (Basil, 2026-09-23). The empty-list guard raises instead of `continue`, so no stage is marked completed while skipped; `run_batch_postprocessing` runs the remaining sessions after a failure, then logs a summary and exits non-zero.
- **P. Zero head** (Basil, 2026-09-23). Extends Decision J: a leading run of `time_nerve == 0.0` exactly, followed by strictly increasing positive times, counts as no nerve time (head only), in the same `no_nerve_time_*` counters; a zero run elsewhere raises. ST14-02 block 01 (360 rows) and ST14-04 block 01 (4 840 rows). Implementation: a run means at least two rows (Phase 5 notes).
- **Q. Viewers not extended** (Basil, 2026-09-23). The stage is not added to the postprocessing viewer stage lists in this phase; idea note `viewer-contact-interpolated-stage.md`.
- **R. Plan fix** (Basil, 2026-09-23). The Phase 3b note calling the ST13-01 `coordinate_space: pca_calibrated` label stale is corrected: RF-centring passthrough by design (`no_cluster_found`), 7 of 11 sessions.
- **S. Checked sessions** (Basil, 2026-09-23). The 11 `valid_configs_ST*` folders already listed in the postprocess DAG YAML's `kinect_configs`; the list is not changed.
- **T. RF passthrough copies keep this run's mtime** (orchestrator, 2026-09-23). `center_on_receptive_field`'s no-cluster passthrough copied the block CSVs, sidecars and forearm PLY with `shutil.copy2`, which keeps the PCA stage's modification times; its input forearm PLY is written after the PCA block files, so `should_process_task` found the stage stale on every run in the 7 passthrough sessions (e.g. ST14-04: PLY 17:13:07.98 > block 01 CSV 17:13:01.46). The copies now use `shutil.copyfile`, as Phase 5 did for the sidecar and PLY copies: bytes preserved, mtime = time of this run. The stage re-runs once per passthrough session, then stays up to date. The only other `copy2` in postprocessing, `fetch_forearm_of_reference` (single input, single output, equal mtimes, and the check is a strict `>`), is never stale and is left unchanged. Prerequisite of Phase 6 (task 6.1).
- **U. Memory-bounded stage and aggregation** (orchestrator, under Basil's standing authorisation, 2026-09-24). The Phase 6 run was killed for low memory during ST16-05 block 12. Cause: the stage held a whole block's long-form table in memory several times over (morph parts, sorted table, per-row point strings, the depth table and its sorted copy, the check's parsed coordinates and canonical copies, the arrow table), about 380–480 B per parquet row at peak (measured, Phase 6 notes); block 12 has ~140–160 M rows. `aggregate_session` read each block parquet whole into pandas plus two Python string lists (~210 B per row of the largest block) and concatenated every block CSV before writing. Rule: memory is bounded by a chunk size, and no output value changes.
  - The morph runs as a stream (`prepare_contact_morph` → `ContactMorphRun.segments()`, one `MorphSegment` per anchor inside the nerve span: its measured entries, then its gap if filled). `interpolate_contact_morph` concatenates all segments, so the review path and its outputs are unchanged.
  - The stage groups whole segments into chunks of ≥ `STREAM_CHUNK_ROWS` = 2 000 000 entries (`iter_morph_chunks`; a chunk never splits a CSV row) and, per chunk, builds the v2 rows (`build_depth_table_chunk`), derives the chunk's string cells (`morph_row_cells`), runs every assertion of `check_table_matches_cells` and the sidecar-vs-morph comparison on it, and writes it. Across chunks it keeps only per-CSV-row arrays; it also checks that each sidecar row is consumed exactly once, that no row is flagged in two chunks, and that the flagged total equals the rows filled.
  - `BlockDepthFieldWriter` validates each chunk as the whole-table writer does, plus `row` sorted across chunks. The metadata (gap counts, including `empty_share_single_vertex`) is known only after the last gap, and pyarrow's `ParquetWriter` fixes the Arrow schema metadata at open (`add_key_value_metadata` does not reach `schema_arrow.metadata`, tested). So chunks are spilled to an LZ4 Arrow IPC file in a temporary directory of the system temp folder (not the OneDrive data folder) and transcoded into the parquet at `close(metadata)`, re-cut into 1 Mi-row groups like a whole-table write. The spill is removed on success and on any exception.
  - `write_session_depth_field` streams record batches (`batch_rows`, default `STREAM_CHUNK_ROWS`), validating each batch as `read_block_depth_field` validates a table, plus `row` sorted across batches. `write_aggregated_csv` writes the session CSV one block at a time: a first pass reads each block to learn the column set and the dtypes `pd.concat` gives (a proxy of row 0 plus each column's first non-NA row keeps dtype, emptiness and all-NA state, which are what concat's typing depends on), and the second pass re-reads, aligns and appends each block. It costs one extra read of each block CSV.
  - No config option: the chunk size bounds memory and changes no output. The postprocess YAML is unchanged. Putting it in the interpolation options would also have changed the `param_*` metadata.

- **39. Review videos from the pipeline stage's outputs** (orchestrator, under Basil's standing authorisation, 2026-09-24; commit 2d233b8). The review harness gets a required YAML option `parameters.source: review_interpolation | pipeline_stage`, with no default. The shipped review YAML declares `review_interpolation`.
  - `review_interpolation` keeps the earlier behaviour and outputs. The renderer was split into a frame source and a drawing loop (`review_video.frame_contacts_from_cells` → `render_review_frames`). The frames of this path are identical to those of the code before the split (checked on a synthetic block).
  - `pipeline_stage` skips the harness's interpolation and renders exactly what `interpolate_contacts_on_forearm` wrote in `blocks_contact_interpolated/`: the stage CSV (`contact_points` + `contact_points_is_interpolated`), the v2 interpolated parquet, the measured sidecar (colour range) and the stage report. The held panel shows the parquet's `is_measured` rows of the last anchor; the interpolated panel shows the parquet rows of each sampled row (`review_stage_source.stage_frame_contacts`).
  - The parquet is never loaded whole (blocks reach 115–150 M rows). It is read one row group at a time (`interpolated_depth_field_io.iter_block_row_groups`), once for the checks (`row`, `is_measured`) and once, alongside the sampled rows, for the frames. A row whose entries run over a row-group boundary is held back until the next group completes it. The largest block of the 8 sessions (ST14-02 block 05, 60.9 M rows) was checked and streamed in 18 s at a peak RSS of 0.99 GB, with no drawing.
  - Before any frame is drawn, `check_stage_block` checks the stage outputs against each other and against the stage report: the parquet metadata and forearm vertex count, `merged_csv`, the report's row count, rows interpolated, measured and filled entry counts, gap counts (against the parquet metadata), parameters (against the review YAML's interpolation options) and forearm PLY. It also checks, per row, that measured entries lie only on the anchors of the nerve-recorded span, one per point of the CSV cell, and that filled entries lie exactly on the flagged rows. The report's counts are logged per block. The header and `review_index.csv` have no counter fields, so none were added.
  - The camera stays `auto_pca`. Its contacts are the distinct positions of the measured sidecars, read one row group at a time (`sidecar_contact_positions`), not the CSVs. The held panel draws the sidecar's float32 positions, not the CSV's text coordinates: on the synthetic block with a 0.01 mm offset they differ by less than 0.06 mm, and statuses and depths are identical.
  - In this mode `source_stage` must be `rf_centered` (the stage's input, Decision L), `interpolate_contacts` must have `enabled: false`, and `render_review_videos` must not depend on it. Otherwise the run raises. The output folder, names (`videos/<block>_<gesture>_<size>_review.mp4` + chapters) and `review_index.csv` are unchanged, and the review folder holds no interpolated CSV.
  - Tests: the frames rendered from `pipeline_stage` inputs are pixel-identical to those from `review_interpolation` inputs made by the same morph (exact grid coordinates, with and without a tail without nerve time). The arrays fed to the renderer are identical. With 5-row row groups, only `read_row_group` is called, once per group per pass, and whole-file reads fail the test. Further tests cover the checks, the sidecar camera contacts and the script's option rules.
  - Re-render of 8 sessions (ST13-01, ST13-02, ST13-03, ST14-01, ST14-02, ST14-04, ST16-02, ST16-03; 60 blocks) from `pipeline_stage`, with a scratch copy of the review YAML (`force_processing: true`). ST13-01's earlier `review_interpolation` outputs were moved to `contact_interpolation_review_old_review_interpolation/`, to be deleted once the new ST13-01 videos verify: a forced re-render deletes same-named outputs first.
- **41. RGB panel pre-check** (orchestrator, 2026-09-24). Before the render, the primary RGB MP4 of every block was resolved through `KinectConfig`, as the harness does. If one were missing, a required per-session option (e.g. `include_rgb_overrides: {<sid>: false}`) would render that session without the RGB panel and log it; an undeclared missing MP4 still raises. The check found all 60 MP4s of the 8 sessions, so no override option was added and every video has its RGB panel.

- **42. Max speed** (orchestrator, for Basil's request "review videos only for the max-speed touches", 2026-09-24). Per session, the max speed is the highest `speed_metadata` over every touch of the session's block CSVs (the CSVs the review reads: the stage CSVs in `pipeline_stage`, `blocks_<source_stage>/` in `review_interpolation`), logged per session with the per-block count of touches at it. The existing rules hold: a touch with more than one speed value raises (`touches_from_block`), and a session with no touch, so no speed value, raises (`session_max_speed`). A required review YAML option `render_review_videos.options.touch_filter: {speed: all | session_max}`, with no default, chooses the mode; `all` is the whole-block behaviour unchanged. The shipped YAML declares `speed: all`; the real max-speed run uses a scratch copy with `session_max`.
  - **The premise "24 cm/s everywhere" does not hold** (read-only count on the stage CSVs of the 9 sessions with stage outputs, 2026-09-24): the session max is 24 cm/s in ST13-01, ST13-03, ST14-02, ST16-02 and ST16-05, 18 cm/s in ST13-02, ST14-01 and ST14-04, and 9 cm/s in ST16-03. The rule is per session as decided, so those four sessions show their 18 or 9 cm/s touches. ST18-01 and ST18-04 were not read (Phase 6 running on them).
- **43. Content.** With `session_max`, a block's video holds only that block's max-speed touches, back to back in time order. Each touch spans its first to last anchor row (after the nerve-span clip, Decision J), cut out of the whole block's `aligned_sample_rows`, so it keeps the full-block video's row sampling, slow-motion factor (the header shows the block's factor), header, panels, colour range and camera; its trail and patch colours are cleared at its first frame, as in the full-block video. Below the header, each data frame is pixel-identical to the full-block video's frame of the same row (synthetic test). Between two touches, a separator card of `separator_frames` frames (required YAML option, integer ≥ 1, shipped `15` = 0.5 s at 30 fps) shows only "next: touch <id> (<speed> cm/s, <force>)", no data; no card opens the video. The chapters list only these touches, with their times in the cut video (card frames counted). The header's block line counts the touches shown and ends with "max-speed touches only (<speed> cm/s)". Renderer: `review_video.VideoSegment` / `SeparatorCard`; the frame sources take the data rows (`segment_rows`) instead of `sample_every_n_rows`; `RenderedVideo.frame_rows` gives the row of each video frame (`-1` on a card). A block whose max-speed touches all fall outside the nerve-recorded span raises (not met on the data).
- **44. No max-speed touch.** A block without a touch at the session max speed gets no video and no chapters. It is logged, and gets a `review_index` row with an empty `video_path` and `video_duration` and `skip_reason = "no touch at session max speed"`. The index gains a `skip_reason` column in both modes, empty on normal rows (column order: …, `video_duration`, `skip_reason`, `verdict`, `notes`).
- **45. Naming.** Max-speed files carry a speed tag: `videos/<block>_<gesture>_<size>_max<speed>cms_review.mp4` and `…_chapters.csv` (e.g. `block-order-01_tap_1-finger_max18cms_review.mp4`; a non-integer speed would read `max1p5cms`). The index is `review_index_max_speed.csv`, so the full-block `review_index.csv` and videos are never written or deleted by this mode, and a whole-block run leaves the tagged files untouched (tested: their mtimes are unchanged). The idempotency check and the pre-render cleanup cover only the tagged names of the blocks that get a video, plus the max-speed index.
- **46. Both review sources, bounded streaming.** `review_interpolation` and `pipeline_stage` give the same max-speed video (synthetic test). In `pipeline_stage`, the frame pass reads only the parquet row groups whose `row` range (from the parquet min/max statistics, which must exist and be in order, else it raises) holds a row of the video; the others are skipped unread (`iter_block_row_groups(..., wanted_rows=)`; test: read counter equals the groups that overlap the selected touches, fewer than half of them on the synthetic block). The check pass (`check_stage_block`) still reads every group (`row`, `is_measured` only), since it checks the block's totals against the stage report. In the whole-block mode every group holds a sampled row at the real 1 M-row group size, so in practice nothing is skipped there (not measured); on the synthetic 5-row groups some are, which the Decision 39 streaming test now expects.
  - Sample (2026-09-24): ST14-04 block-order-01 (tap, 1-finger), `pipeline_stage`, `session_max`, output redirected to the scratchpad by calling `render_review_videos_task` directly (`scratchpad/maxspeed/run_sample.py`). Session max 18 cm/s (34 of the block's 72 touches; blocks 02 and 03 have none). 4 104 frames = 2:16.8 of video, rendered in 46 s, against 22 232 frames = 12:21 for the full-block video of the same nerve span (18 %). Frames checked by eye: a touch frame (header with the note, both panels, RGB) and a card ("next: touch 40 (18 cm/s, light)").
  - Estimate for the 9 sessions with stage outputs (read-only: `frame_index`, `single_touch_id`, `speed_metadata`; nerve-span clip not applied, which changed nothing on the ST14-04 sample): 1 438 touches at the session max in 19 of 76 blocks, 101 208 frames = 56 min of video (full-block: 939 min). ST16-05 alone is 25 min (739 touches, 7 videos).

- **54. Interpolate only within one validated touch** (orchestrator, under Basil's standing authorisation, 2026-09-24). Found by a read-only check (`scratchpad/measure.py`): the gap rule never read `single_touch_id`; it filled whenever two consecutive Kinect frames both had contacts. In ST13-01, ST14-02 and ST16-05, 16–26 % of the interpolated rows lay outside any touch, and 333 / 530 / 1 348 gaps crossed a touch boundary or lay fully outside touches.
  - **Gap rule.** A new required interpolation option `touch_scope: within_touch | any`, with no default. `within_touch` fills a gap only when both anchors carry the same `single_touch_id` > 0 (*validated touch*, Definitions). Every other gap that passes the frame and contact rule stays empty and is counted under a new reason, `touch_boundary`: two different touches, touch ↔ no touch, and no touch ↔ no touch. `any` reproduces the earlier rule exactly: every pre-existing test runs with `any`, including the review CSV pinned by SHA-256 to the pre-Decision M code. `within_touch` is shipped in both the postprocess DAG YAML (`interpolate_contacts_on_forearm`) and the review YAML (`interpolate_contacts`), and a test keeps them equal. The review script now reads its options through `InterpolationParams.from_options`, as the stage does. `touch_scope` is recorded as `param_touch_scope`.
  - **Labels.** The caller reads `single_touch_id` and passes it into the morph as an array (`touch_ids`, one value per row, read on the anchor rows only). `interpolate_contact_points` and `interpolation_rules` do not know the column. A missing (NaN), non-finite, non-integer or negative label on any anchor row raises, whatever the scope (`interpolation_rules.touch_ids_at_anchors`). Rules: `apply_touch_scope`, `touch_id_per_row`. The standalone `interpolate_depth_field.py` reads no labels; its `touch_boundary` is always 0 (documented at the call-site).
  - **`in_valid_touch`.** The stage CSV gains a second column after `contact_points_is_interpolated` (Definitions). Otherwise it stays byte-identical to `rf_centered`. The aggregated CSV carries it through unchanged. The interpolated parquet gains `touch_id` int32 (= `in_valid_touch` of the entry's row), in **block schema v3** and **session schema v2**. The readers accept only these versions: a block v2 or session v1 file raises with a message to recompute. With `within_touch`, the stage asserts that no interpolated row has `in_valid_touch` = 0. The report gains `n_rows_in_valid_touch`. `gap_counts` (report JSON, parquet metadata, session `blocks`) gains `touch_boundary`.
  - **Review.** In `pipeline_stage` mode, `review_stage_source` checks the parquet's `touch_id` against the CSV's `in_valid_touch` row by row, in the check pass (`CHECK_COLUMNS` + `touch_id`). It refuses a stage CSV without `in_valid_touch` with a message to recompute. The header and `review_index.csv` show no gap reasons, so they are unchanged.
  - **Tests.** Rules; `within_touch` fills only same-touch gaps, identically to `any` on those gaps, with `touch_boundary` counts (morph and stage level); the `in_valid_touch` rules (0 before the first frame, the label on frames, carried forward, the carried value in a NaN tail); missing or invalid labels raise; a missing column raises; option validation; schema v3/v2 round trip through the stage, aggregation and readers; old versions refused by `read_*`, `iter_block_row_groups` and the session writer; review touch-id check. The streaming tests are unchanged and pass (chunked stage = whole-table write, now with `touch_id`). Full suite: 1 017 passed, 7 skipped.
  - **Real-data check** (read-only inputs, stage function into `scratchpad/d54/`, `scratchpad/d54_realdata.py`; "before" = the Phase 6 output of the same block):

    | block | gaps filled before → after | touch_boundary | rows interpolated before → after | interpolated rows outside a validated touch, before → after | runtime |
    |---|---|---|---|---|---|
    | ST14-02 block 02 (whole hand) | 1 347 → 839 | 508 | 43 548 → 27 124 | 16 295 → 0 | 209 s |
    | ST13-01 block 01 | 882 → 882 | 0 | 28 515 → 28 515 | 0 → 0 | 23 s |

    In both blocks, `onset`, `offset`, `frame_skip`, `no_contact` and `no_nerve_time_*` are unchanged, and filled + `touch_boundary` equals the earlier filled count. No row is filled now that was not filled before. `in_valid_touch` equals the forward-filled `single_touch_id`. Every parquet entry's `touch_id` equals its row's `in_valid_touch` (0 mismatches), and no filled entry has `touch_id` 0. ST14-02 block 02's parquet falls from 35.5 M filled entries (plus the measured ones) to 17.5 M entries in total, measured included, and `empty_share_single_vertex` from 378 to 232. ST13-01 block 01 had no cross-touch gap. Its session's share of 16–26 % lies in its other blocks.
  - **Recompute required (Phase 6).** Every existing `blocks_contact_interpolated/` output, session parquet and aggregated CSV of the 11 sessions predates this decision, and the new readers refuse them. `should_process_task` does not see a code or option change, so the stage must be rerun with `force_processing: true` on `interpolate_contacts_on_forearm` (then `aggregate_session`), and the review videos re-rendered from the new outputs.

## Noted, out of scope

- `find_single_touches.py:37-43` silently fills in `tap` / `normal` when metadata columns are missing, which breaks the fail-fast rule. It did not trigger for these two sessions. Recorded in an idea note, `docs/development/plans/ideas/fail-fast-single-touch-metadata.md`.

---

## Timeline

| Phase | Estimated Effort | Dependencies |
|-------|-----------------|--------------|
| Phase 1 — history import | 0.5 day | None |
| Phase 2 — fail-fast adaptation | 1–1.5 days | Phase 1 |
| Phase 3 — review harness + run | 1–1.5 days | Phase 2 |
| Phase 3b — harden depth-field tool | 0.5 day | Phase 2 |
| Phase 4 — tests & docs | 0.5–1 day | Phases 2–3 |
| Phase 5 — pipeline integration (2026-09-23) | 1 day | Phases 3, 3b, 3c |
| Phase 6 — recompute the 11 checked sessions (2026-09-23 or later) | 0.5 day + run time | Phase 5 |

---

## References

- Source branch: `origin/dev-haonan-interpolate-contact-point` @ `e4c264950630c0d1b6fff56516273f839bc90b5e` (author `qsm9za@virginia.edu`)
- Knowledge base: `bug-rf-explorer-nearest-vertex-distance.md`, `note-spatial-alignment-pipeline.md`, `bug-rf-explorer-contact-parsing-scale.md`, `issue-open3d-filament-opengl-crash.md`, `note-artifact-serialization-formats.md`, `note-git-merge-autonomous-fast-forward.md`, `note-kinect-depth-access-single-path.md`
- Pattern sources: `code/scripts/postprocess_workflow_kinect_auto.py`, `code/src/utils/pipeline/session_config_resolver.py:13`, `code/src/postprocessing/gui/stage_depth_field.py:752`, `code/src/preprocessing/common/data_access/video_mp4_manager.py:37`

## Modified Files

<!-- auto-generated by /plan-implement — do not edit manually -->
- code/scripts/_4_merging/aggregate_blocks_session.py
- code/scripts/_5_postprocessing/__init__.py
- code/scripts/_5_postprocessing/center_on_receptive_field.py
- code/scripts/_5_postprocessing/interpolate_contacts_on_forearm.py
- code/scripts/contact_interpolation_review.py
- code/scripts/postprocess_workflow_kinect_auto.py
- code/src/postprocessing/contact_interpolation/__init__.py
- code/src/postprocessing/contact_interpolation/interpolate_contact_points.py
- code/src/postprocessing/contact_interpolation/interpolate_depth_field.py
- code/src/postprocessing/contact_interpolation/interpolated_depth_field_io.py
- code/src/postprocessing/contact_interpolation/interpolation_params.py
- code/src/postprocessing/contact_interpolation/interpolation_rules.py
- code/src/postprocessing/contact_interpolation/pipeline_stage.py
- code/src/postprocessing/contact_interpolation/README.md
- code/src/postprocessing/contact_interpolation/review_camera.py
- code/src/postprocessing/contact_interpolation/review_stage_source.py
- code/src/postprocessing/contact_interpolation/review_tasks.py
- code/src/postprocessing/contact_interpolation/review_touch_filter.py
- code/src/postprocessing/contact_interpolation/review_touches.py
- code/src/postprocessing/contact_interpolation/review_video.py
- code/src/postprocessing/contact_interpolation/surface_morph.py
- code/src/postprocessing/depth_field_stage_io.py
- code/tests/test_contact_interpolation.py
- code/tests/test_postprocess_contact_interpolation_stage.py
- configs/contact_interpolation_review_dag.yaml
- configs/launcher.yaml
- configs/postprocess_workflow_kinect_auto_dag.yaml
- docs/changelogs/contact-interpolation-import.md
- docs/development/knowledge-base/note-importing-collaborator-history.md
- docs/development/knowledge-base/README.md
- docs/development/plans/active/contact-interpolation-import.md
- docs/development/plans/ideas/empty-share-leave-unfilled.md
- docs/development/plans/ideas/fail-fast-single-touch-metadata.md
- docs/development/plans/ideas/harden-depth-field-interpolation.md
- docs/development/plans/ideas/viewer-contact-interpolated-stage.md
