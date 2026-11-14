# Plan: Contact group IDs in the stored output

**Created:** 2026-11-03
**Author:** Basil Duvernoy
**Status:** Phases 1 and 2 implemented without the Phase 0 page, by Basil's instruction of 2026-11-03; the working proposals were used and remain his to change. Phase 3 run and Phase 4 check pending
**Base Branch:** `feature/contact-features-1khz` at `f479fe6` (verify first, see "Which code made the data")
**Branch:** `feature/contact-group-ids`, merged into `feature/contact-depth-fixed-direction` before the shared rerun (working proposal, tab 7)
**Depends on:** `docs/development/plans/pending/contact-depth-along-fixed-direction.md`. Read it first. Its rerun is the one this plan shares.

---

## Stop rule: read this first

**Your first task is not code.** Read this plan and the files it names, then invoke the `explain-visually` skill (`C:\Users\basil\.claude\skills\explain-visually\SKILL.md`) and build a page that shows Basil what you understood. Then **stop and wait for his reply**. Do not write code, create the branch or run a pipeline before he approves. See Phase 0.

If this plan and the code disagree, trust the code, say so on the page, and do not work around it.

**How to read the numbers.** `[V]` means checked while writing this plan, on the code at `f479fe6` or on the data. `[R]` means carried over from an earlier report and not rechecked. Verify any you rely on.

---

## Overview

**What:** store the contact group ID of each contact point of each Kinect frame, in a new file written during the depth plan's rerun.
**Why:** so the analysis repository reads one stored definition instead of keeping its own copy of the rule.
**How:** a small new task labels the same points the analysis repository's contact speed reads, with the existing `cluster_points`. No existing file changes.

## Problem

Today no stored file holds a group ID. `cluster_points` works them out in memory and they are then thrown away. The analysis repository's contact speed recomputes them.

### Three things Basil must see first

**1. A stored ID adds no new information, and recomputing is already cheap.** The label is a pure function of a frame's `contact_points` cell and two numbers: 4 mm and 3 points. `[V]`
- Labelling costs about 4.5 ms per frame at 431 points per frame, at Idle priority (6591 frames). `[V]`
- Over all 203 950 Kinect frames of the 11 neurons that is about 15 minutes for one worker. That is an upper bound for this point set, as frames without contact take no time. The preprocessing cells hold more points, 671 per frame against 431, so allow up to about 30 minutes. `[V, extrapolated]`
- The whole contact speed step, labels included, took about 1 to 2 minutes for all 4575 strokes on 4 workers (`recomputed\` first file 14:16:41, `per_stroke_contact_speed.csv` 14:17:48). `[V, from file times]`

So what storing buys is **one definition kept with the data**, not saved time or new data. Basil has decided to store them. This plan does that, and the page must state this plainly so he decides knowing it.

**2. Taking advantage of the rerun saves almost nothing, because labels never needed the morph.** The earlier proposal puts the labels in the 3.3 to 6 hour interpolation stage (see "Costs"). A separate task needs no morph and no rerun of anything else. The depth rerun is a sensible moment to do it, not a saving.

**3. Where the IDs are computed decides whether they match the analysis repository.** This breaks the earlier proposal.
- The analysis repository's contact speed does **not** read the merged files. It reads `contact_points` from `2_processed\kinect\<session>\block-order-NN\kinematics_analysis\*_contact_and_kinematic_data.csv` (`av2_velocity.py:55`, `:68`). `[V]`
- The interpolation stage clusters a different point set: the same cell after deduplication (`deduplicate_xy_points.py:457`) and after snapping each point to a forearm vertex by x and y only (`project_contacts_onto_forearm.py:146`). `[V]`

Measured on one single-mode and one multi-mode block of each of the 11 neurons, up to 300 evenly spaced contact frames per block, 6591 frames in all: `[V]`

| Comparison | Result |
|---|---|
| Same number of points in both sets | 654 of 6591 frames (9.9%). Median stage points ÷ preprocessing points: 0.63 |
| Same number of groups | 6213 of 6591 frames (94.3%) |
| Same number of groups, multi-mode blocks | 2927 of 3300 frames (88.7%). Worst pair, ST16-03: 76.3% |
| Same number of groups, single-mode blocks | 3286 of 3291 frames (99.8%) |

ST18-01 is the only neuron whose point count survives: 600 of its 600 sampled frames keep the count, against 54 of the other 5991. Its points still move slightly (median about 0.1 mm), and its group count agrees in 598 of 600 frames, the highest of the 11 neurons; the others range from 88.0% (ST16-03) to 98.2% (ST14-04). **So the earlier check, 900 of 900 on ST18-01, was run on the neuron least able to show this problem.** That check also compared the analysis copy with `cluster_points` on the same preprocessing cell (`g09_groups_match_upstream.py:41-43`). It never touched what the stage clusters. It proves the rule was copied correctly, nothing more.

Worked example: in ST18-01 block 02, frame 802, the preprocessing points give 6 groups and the stage points 7, with the same point count. `[V]`

Stored IDs taken from the interpolation stage would therefore fail the check this plan's handover requires, unless the analysis repository also changed which points its contact speed reads, and that would change velocity values.

### The earlier proposal does not work as written

It put a `patch_id` column in `interpolated_depth_field_io.py`, filled in `interpolate_depth_field.py`. `[V]`
- **`interpolate_depth_field.py` is not in the pipeline.** `pipeline_stage.py:54` says so; the stage takes only `load_depth_field` from it (`:90`). The morph runs through `interpolate_contact_points.py`. A column filled there would never reach a file.
- **A new column breaks every analysis reader until that repository changes.** `contact_depth_field_interpolated_io.py:341-347` refuses any schema not exactly equal (used at `:469`, `:504`, `:575`). Both repositories also pin the version.
- **94.6% of the rows would have no meaningful value.** The parquet holds 64 927 431 measured rows and 1 128 940 973 filled rows across the 99 blocks.
- **Labels are not computed on most frames today.** See "Which point sets have IDs".

## What is decided and what is not

**Decided by Basil:**
- The group IDs go into the stored output during this rerun, in `social-touch-semi-controlled`.

**Rule carried over from the depth plan, not a separate decision by Basil:** output goes to new columns or new names unless he says otherwise. This plan also proposes leaving the analysis repository's changes out.

**Not decided: these are the plan's working proposals. Each becomes a numbered tab on the Phase 0 page:**
1. **Still store them, given the Problem section?** Proposal: yes, as he decided. The tab only makes sure he sees the cost and the benefit.
2. **Which points.** Proposal: the preprocessing cells, because they are what contact speed reads, so the IDs match it with no change to any velocity. Alternatives: the stage's points, which suit the receptive field loaders but mean velocity must change source; or both.
3. **Name.** Proposal: `contact_group_id`. The code says "patch" and the earlier proposal said `patch_id`.
4. **Per frame or followed over time.** Proposal: per frame only. See "What the ID means".
5. **Which files.** Proposal: a new per-block file and no new column anywhere. See "Technical design".
6. **In-between rows.** Proposal: no ID on morphed rows.
7. **Branch and rerun.** Proposal: shared rerun, own branch merged into the depth branch. See "Sequencing".
8. **If the depth plan's Phase 2 choice is delayed.** Proposal: wait. See "Sequencing".
9. **What happens to existing data in the rerun.** See "Rerun safety". This one applies to the depth plan too.

## Goals

### In scope
1. A task that writes one group ID per stored contact point, under a new file name.
2. Tests: known answers, determinism, existing files untouched.
3. A run during the depth plan's rerun, and a handover with a check on all 11 neurons.

### Out of scope
- Any edit to the analysis repository. Its reader, its contact speed and its rebuild are its own work.
- Changing the morph, `cluster_points`, the 4 mm rule or the 3 point rule.
- Changing `contact_points`, the depth field or any existing column.
- Storing `pair_clusters`' matching (undecided in tab 4, not planned).
- Depth itself. That is the depth plan.

## Success criteria

- [ ] Every stored contact point of the 11 neurons has exactly one ID, with one row per point of the source cell, in cell order.
- [ ] Stored IDs give the same partition as the analysis repository's `groups_of` on every contact frame of all 11 neurons, not a sample.
- [ ] Two runs in separate processes give identical label values.
- [ ] Every file present before the task runs is unchanged by the task, by checksum.

## Definitions

- **Contact point:** one entry of a frame's `contact_points` cell, duplicates included.
- **Contact group:** the output of `cluster_points(points, 4.0, 3)` for one frame.
- **Same partition:** the same points grouped together, whatever the numbering.

---

## Questions answered from the code

Everything here was read at `f479fe6`, in `F:\GitHub\touch_projects\social-touch-1khz-wt`, unless named otherwise. Analysis repository: working tree at `c570ecd`, which has uncommitted changes. `[V]`

Where the short file names live:
- Parent code: `F:\GitHub\touch_projects\social-touch-1khz-wt\code\src\postprocessing\contact_interpolation\` and `F:\GitHub\touch_projects\social-touch-1khz-wt\code\scripts\` (`_3_preprocessing`, `_4_merging`, `_5_postprocessing`).
- Analysis readers: `F:\GitHub\touch_projects\social-touch-semi-controlled-analysis\src\analysis\receptive_field_mapping\data\`. `statistical.py`: `F:\GitHub\touch_projects\social-touch-semi-controlled-analysis\src\analysis\touch_analytics\representation\feature_characterization\`.
- `av2_velocity.py`: `F:\GitHub\touch_projects\figure_review_2026-10-05\rf_boundary_methods_investigation\stats_design\analysis_v2_velocity\code\`.
- `gc1_compute.py`: `F:\GitHub\touch_projects\figure_review_2026-10-05\tap_24cms_velocity_investigation_2026-11-03\st18_01_stroke\group_centre_velocity\code\`. `g09_groups_match_upstream.py`: `code\` under `st18_01_stroke`.
- `cs1_contact_speed.py`, `recomputed\`, `per_stroke_contact_speed.csv`: `F:\GitHub\touch_projects\figure_review_2026-10-05\rf_boundary_methods_investigation\stats_design\touch_response_curves_input_contact_speed\`.
- Data: `F:\liu-onedrive-nospecial-carac\_Teams\Social touch Kinect MNG\02_data\semi-controlled\` (`2_processed\kinect`, `3_merged`).

### 1. Which rerun does this share?

The depth plan changes `objects_interaction_processor.py`. The path from there to what the analysis repository reads:

| # | Stage | Where | Touches group labels? |
|---|---|---|---|
| 1 | `compute_somatosensory_characteristics` writes the kinematic CSV and the depth sidecar | `preprocess_workflow_kinect_auto.py:584`, `:379`, `:383` | No. **Contact speed reads this file** |
| 2 | `unify_processed_data` | `:603` | No |
| 3 | Merging: `unify_dataset`, `filter_by_neural_quality`, `filter_contact_depth_field_by_neural_quality` | `merging_pipeline_neuron_to_kinect_auto.py:180`, `:233` | No |
| 4 | Postprocessing steps 0 to 5: forearm, ICP, deduplicate, project, PCA, RF centring | `postprocess_workflow_kinect_auto.py:523-597` | No, but steps 2 and 3 change the points |
| 5 | `interpolate_contacts_on_forearm`: the only place labels are computed | `:599-614`, `surface_morph.py:497` | Yes, in memory, then dropped |
| 6 | `aggregate_session`, which the receptive field loaders and session CSV depend on | `:616-628` | No |

**The depth plan does not say where its rerun stops.** Its Phase 4 names no stage. Two cases:
- **It runs to stage 6.** This is needed if the new depth must reach the aggregated CSV. Rewriting stage 1's files makes every later stage stale, as the check compares file times only (`should_process_task.py:107`). Stage 5 then needs its fixed list extended for a `_1khz` version (`pipeline_stage.py:115`).
- **It stops earlier.** Stage 5 never runs.

**Under this plan's proposal, neither case matters.** The labels are written right after stage 1, which the depth plan must run in any case.

**If Basil chooses the stage's points instead (tab 2)** and the depth rerun stops early: the task can still read the existing stage CSV without a morph, at the same 15 to 30 minutes, so stage 5 need not be added. Putting the labels *inside* stage 5 is what would cost hours: a fifth output file reads as missing, so every block reruns the morph (`interpolate_contacts_on_forearm.py:163-168`).

**Does the depth change alter points or labels?** By the depth plan's own terms, no: it keeps area and the signed depth field, and the points come from that same frame object (`objects_interaction_processor.py:123`). That is its stated intent, not a measurement. Phase 3 here checks it.

### Costs

| Step | Time | Source |
|---|---|---|
| New labelling task, 11 neurons, 1 worker | about 15 to 30 minutes | `[V, extrapolated]` |
| Stage 1, one past run across the 11 neurons | about 30 minutes (2026-08-17 19:18 to 19:47), apart from a few files with other dates | `[V, file times]`; assumes that was a real compute |
| Stages 2 and 3 | unknown | no timings found |
| Stage 4, per session | 2 minutes (ST13-01, 4 blocks) to 16 minutes (ST18-01, 16 blocks) | `[V, file times]` |
| Stage 5, all 99 blocks | 5.99 hours recorded in the reports; ST16-05 alone 3.93 hours. The 1 kHz plan's baseline says 3.32 hours | `[V]` |
| Analysis rebuild after the depth rerun | about 1 to 1.5 hours | `[R]`, depth plan |

### 2. Which point sets have IDs?

| Point set | IDs today | Under this plan |
|---|---|---|
| Preprocessing cells, all frames | None. Only recomputed by the analysis scripts | **Stored** |
| Measured rows of the parquet, `is_measured` true | None. In memory only for multi-mode gap ends, from the CSV cell, not from the parquet's own x, y, z | Not stored, unless tab 2 says so |
| Filled rows, `is_measured` false | None, and no natural value | Not stored |
| 1 kHz columns, `*_1khz` | Not applicable: one number per row, no points (`pipeline_stage.py:115-118`) | Not applicable |

**Labels are computed on far fewer frames than the earlier report implies.**
- In a single-mode block the morph does not cluster at all (`interpolate_contact_points.py:645`, `surface_morph.py:495-496`). 55 of the 99 blocks are single-mode. `[V]` There, labels exist only for up to 200 early frames, to choose the mode (`surface_morph.py:516`, `:526`).
- In a multi-mode block only frames at the ends of a filled gap are clustered.
- Contact speed labels every contact frame in both kinds of block. So the stored ID must mean "the output of `cluster_points`", not "the groups the morph used". In a single-mode block these can differ: 2.9% of sampled preprocessing frames in those blocks have more than one group, yet the morph treated each as one. `[V]`

**A morphed row has no natural ID.**
- `morph_paths` flattens the paths and drops which group pair each came from (`surface_morph.py:759-765`).
- Paths from two pairs can land on one vertex and be merged, deepest wins (`interpolate_contact_points.py:269`).
- A merge or split divides a group between several others (`surface_morph.py:697-708`), so one source ID does not give one in-between ID.
- Any ID there would mean "the pair index in this gap", valid for one gap, and undefined in single-mode blocks. Inventing it needs a tie rule nobody has asked for. Contact speed uses Kinect frames only, so it isn't needed.

**Which file does the analysis repository read?**
- Contact speed, a sandbox script outside that repository: the kinematic CSV above. It labels with `groups_of` (`gc1_compute.py:52-65`), via `cs1_contact_speed.py`.
- Receptive field loaders, in the repository: the block parquet through `load_block_contacts` (`interpolated_contacts.py:62-66`, `:240`). They use no groups. No file in `src\analysis` uses `cluster_points`.

**Do not read labels from the parquet's x, y, z and assume they match the stage's.** `cluster_points` on the stored float32 positions gave a different partition from the same frame's CSV cell in 47 of 6591 frames (0.7%). All 47 are in multi-mode blocks. `[V]` A 0.1 mm change can cross the 4 mm line.

### 3. What does the ID mean?

- **Unique only within one frame of one block.** Group 0 in frame 10 and group 0 in frame 11 need not be the same patch.
- **Numbering depends on point order.** Known answers run through the real function, with patch A, patch B and a 2-point speck: `[V]`

| Input order | Labels |
|---|---|
| A, speck, B | `[0 0 0 1 1 1 1 1]` |
| B, speck, A | `[0 0 0 0 0 1 1 1]` |

  The groups number by the first surviving member in cell order (`surface_morph.py:460`, `:433-436`). Two isolated points below the minimum give `[0 0]`, one group, by design (`:469`). Points exactly 4 mm apart join.
- **Deterministic?** Two calls in one process gave identical labels on all 6591 frames. `[V]` I did not compare separate processes. The reasoning: pairs are integer tuples, which hash the same in every process, and component numbers come from visiting points in order, whatever the edge order. That is plausible, not proven. Phase 1 tests it.
- **Per frame is enough for contact speed.** It follows groups itself by shared points between consecutive frames, then treats each connected piece as a simple step, merge, split or complex event (`gc1_compute.py:68-70`, `:85-100`). What it needs is the label plus which point is which.
- **`pair_clusters` would not serve it.** It uses a different rule: mean geodesic distance with a one-to-one match (`surface_morph.py:666-710`). It runs only on filled gaps of multi-mode blocks. Storing it would add a second, conflicting idea of "the same group".

**Smallest thing that serves it:** per frame, per point, in cell order. **Undecided extras (tab 4):** a numbering that doesn't depend on point order, and a stored follow-through ID.

### 4. Who else reads these files?

| Reader | Effect of a new column in the block or session parquet | Effect of a new file (proposal) |
|---|---|---|
| Analysis: `contact_depth_field_interpolated_io.py:100-107`, `:341-358` | **Refuses the file** unless changed. Every receptive field loader goes through it | None |
| Analysis: tests and `docs\data-contracts\contact-depth-field.md:334` | Pinned to v3; must change | None |
| Parent: `interpolated_depth_field_io.py:232-233`, `:481`, `:524`, `:635` | Exact columns and schema; needs v4 | None |
| Parent: `review_stage_source.py:207`, `:283` | Via the strict reader above | None |
| Parent: `aggregate_blocks_session.py:30`, `:178` | Via the strict writer above | None |
| Parent: `test_postprocess_contact_interpolation_stage.py:463`, `:489` | Pinned; `schema_version: 4` is tested as refused | None |

A numeric column in a block **CSV** has a further trap: `statistical.py:59-60` aggregates every numeric column not in its exclusion list (`:15`), so a group ID would silently become a feature with a mean. The merging stage would also carry a text column through all stages (`merge_neural_and_kinect_data.py:146`), where deduplication would then leave it out of step with its `contact_points`.

**Caches:** the analysis repository compares parquet file times against its caches (`touch_population_data.py:221`), so rewriting existing parquets triggers rebuilds. The depth rerun causes that anyway. A new file does not.

**Handover items if the column route were chosen instead:** the analysis repository's reader, tests and data contract must change at the same time, or all its receptive field stages stop. Under the proposal the only handover is a new reader, written when wanted.

### 5. Rerun safety

- **Existing columns stay byte-identical, because no existing file is written.** The new task writes only a new name.
- **Clustering is deterministic** as far as tested; see question 3.
- **What this plan's task overwrites:** only its own output, on a rerun.
- **What the depth rerun overwrites is a separate and larger matter.** If it runs to stage 6, the pipeline deletes each stale output first (`interpolate_contacts_on_forearm.py:168`) and rewrites it under the same name. That covers `blocks_*` and the aggregated files: 80.3 GB under `3_merged` for the 11 neurons. `[V]` This conflicts with the depth plan's Phase 4, "overwrite no existing data unless Basil says so". The stages have no option for other names. The earlier practice was a `_backup_pre_*` folder per session, and those exist on disk. Raise this on the page (tab 9), and do not settle it here.
- **Time:** see "Costs".

---

## Technical design

### Approach

One new per-block file, one new task, the existing function.

**File:** beside its source, in `kinematics_analysis\`: `<stem>_contact_group_ids.parquet`. Schema `contact_group_ids`, version `1`, exact columns:

| Column | Type | Meaning |
|---|---|---|
| `frame_index` | int32 | Kinect frame, as in the CSV |
| `point_index` | int32 | 0-based position in that frame's `contact_points` cell |
| `contact_group_id` | int32 | group number, 0-based, unique only within the frame |

**Worked example.** A frame with cell `[p0 p1 p2 p3 p4 p5]`, where p0 to p2 link within 4 mm, p3 to p5 link within 4 mm, and the two sets are 10 mm apart, gives six rows: `point_index` 0 to 5, `contact_group_id` 0, 0, 0, 1, 1, 1. A frame with no contact has no rows.

**Metadata, all required:** `schema`, `schema_version`, `produced_by`, `source_csv`, `source_sha256` (of the source CSV), `cluster_eps_mm`, `min_cluster_size`, and `code_commit`, read from git at run time. Do not hard-code it: the `source_commit` constant `e4c2649` shows why (`pipeline_stage.py:112`).

**Task:** `label_contact_groups` in `preprocess_workflow_kinect_auto.py` and its DAG, after `compute_somatosensory_characteristics`. It must **not** be an input of `unify_processed_data`, so it can't make stages stale. It must **not** be added to `compute_somatosensory_characteristics`'s outputs, because a missing output would rerun that stage (`compute_somatosensory_characteristics.py:67-73`) and cascade through the 6 hour stage.

**Parameters:** required in the DAG with no default. The task always passes them to `cluster_points`, whose own defaults (`surface_morph.py:441-442`) are not to be relied on. A test asserts they equal `cluster_eps_mm` and `min_cluster_size` in `postprocess_workflow_kinect_auto_dag.yaml:87-88`.

**One definition:** import `cluster_points`. Never copy it.

### Alternatives

| Approach | For | Against | Status |
|---|---|---|---|
| New file, preprocessing points | Matches contact speed; no existing file changes; right after the stage the depth plan must run | Not in `3_merged`; a second file to read | Working proposal |
| New file, stage points | Beside the parquet; suits receptive field code | Does not match contact speed on 5.7% of sampled frames by group count, and on most frames the points differ; velocity must change source | Tab 2 |
| Column in the existing parquet | One file | Breaks all analysis readers; 94.6% of rows have no value; needs the morph to rerun | Rejected unless Basil prefers it |
| Text column in the block CSV | Travels with the cell | Goes out of step at deduplication; a large CSV gets larger | Rejected unless Basil prefers it |
| Store nothing, publish the rule | No work at all | Against Basil's decision. Listed because it is what the evidence alone suggests | Tab 1 |

### Module contracts

| Module | Responsibility | In → out | Must not know |
|---|---|---|---|
| Labelling function, new | One frame's labels, or a block's table | parsed points + eps + min size → labels | Files, sessions, DAG |
| `contact_group_ids_io.py`, new | Write and read the file; strict on schema and version | table + metadata ↔ parquet | Clustering, sessions |
| Task script, new, in `_3_preprocessing/_4_somatosensory_quantification/` | Paths and up-to-date check; asserts one row per point | CSV path → parquet path | The morph, depth |

## Known difficulties to design for

- **Point order is part of the key.** Stored IDs are valid only against the CSV they came from. `source_sha256` exists for this, and any reader should check it. A rewritten CSV with the same cells still changes that hash: the task's up-to-date check will relabel it, so that case costs only time.
- **Kinematic cells hold more points than the depth field downstream.** IDs here do not map row by row onto `3_merged`. If the receptive field code ever wants groups, that is another decision (tab 2).
- **Forearm scans swap within a block.** Coordinates in these cells are per scan. Labels are per frame, so this doesn't touch them. Contact speed's shared-point step across a swap is existing behaviour and not this plan's concern.
- **Blocks beyond the 11 neurons.** `2_processed\kinect` also holds other sessions (for example ST14-03, ST15-01, ST16-04, ST18-02), and ST14-02 and ST16-02 each have one more kinematic file than merged block, dated 03-12. `[V]` Scope is the DAG's session list; report what ran by name. Do not guess.
- **Malformed cells.** The parser raises (`surface_morph.py:158`). Keep it that way.

## Which code made the data

- **Interpolation stage:** all 99 current reports carry `contact_features_1khz`, a section only `feature/contact-features-1khz` writes, dated 2026-10-02 and 2026-10-03. Worktree `F:\GitHub\touch_projects\social-touch-1khz-wt`, head `f479fe6`, clean. `[V]`
- **Preprocessing:** kinematic files for the runs in scope are dated 2026-08-17, before the commit that last touched the processor, `2e542b8` (2026-08-18 08:16). So the code that wrote them was probably that commit's uncommitted form. Not proven. `[V for the dates]`
- **Branch difference:** between `f55fb29` (main folder, `fix/stale-forearm-reference`) and `f479fe6`, preprocessing and merging code are identical, and `surface_morph.py` is identical. The stage files and `configs/postprocess_workflow_kinect_auto_dag.yaml` differ. `[V]`
- **Earlier line numbers:** the ~439, ~481, ~666 and ~240 in the earlier report match `f479fe6`. `[V]`
- **Claims from the earlier report that hold:** 4 mm and 3 points; `review_video.py:240` for colour; the merged parquet's columns; no stored group column; 900 of 900 frames; 8% for mesh edges in block 14 (25 of 300; block 4 was 76%, block 3 99%). `[V]`
- **The evidence table above** came from a read-only script, kept at `C:\Users\basil\AppData\Local\Temp\claude\b09d23a8b5735585\b4e81c8b-29e9-4b51-a861-3ccfde426d4c\scratchpad\q_groups.py`, result `groups_a.csv` beside it. That folder is temporary. Phase 0 repeats the comparison and saves it with the page.

Confirm all of this before branching, and state the base you intend to use on the Phase 0 page.

## Sequencing against the depth plan

**One rerun, not two.** The order:
1. This plan, Phase 0, can run alongside the depth plan's Phase 0. Basil answers both.
2. This plan's Phases 1 and 2, on `feature/contact-group-ids` from `f479fe6`. They need no depth decision and touch no data.
3. Depth plan Phases 1 to 3, on `feature/contact-depth-fixed-direction`, same base.
4. Merge `feature/contact-group-ids` into `feature/contact-depth-fixed-direction`. Expect no conflict in the depth code; both touch workflow and DAG files lightly.
5. One rerun from that head: `compute_somatosensory_characteristics`, then `label_contact_groups`, then whatever else the depth plan runs.
6. One handover, both plans, same commit.

**If the depth plan's Phase 2 choice is delayed:** by default this plan waits at step 4, because Basil decided the IDs arrive during this rerun, and no data is written. Labels don't depend on the depth choice, so tab 8 offers the alternative: run the task now on the existing cells. It writes only new files, 15 to 30 minutes. When the depth rerun later rewrites the CSVs the task relabels by file time, and Phase 3's comparison shows whether any label changed. Only Basil chooses this.

---

## Implementation Plan

### Phase 0: Show your understanding, then stop
**Goal:** Basil sees what you understood, in pictures, and corrects it before anything is built.

- [ ] Read this plan, the depth plan, `surface_morph.py`, `pipeline_stage.py`, `interpolated_depth_field_io.py`, the postprocess and preprocess workflow scripts, and in the analysis repository `contact_depth_field_interpolated_io.py`, `interpolated_contacts.py`, `docs\data-contracts\contact-depth-field.md`, and `gc1_compute.py` under `F:\GitHub\touch_projects\figure_review_2026-10-05\tap_24cms_velocity_investigation_2026-11-03\st18_01_stroke\group_centre_velocity\code\`.
- [ ] Repeat the point-set comparison, read-only, 1 worker at Idle, and save the script and table in the page's folder.
- [ ] Invoke the `explain-visually` skill. Follow it fully: a subagent builds the page, a fresh subagent does the cold read, and the main session opens it once. Put the page in `F:\GitHub\touch_projects\figure_review_2026-10-05\contact_group_ids_plan_understanding\`, not in this repository.
- [ ] The page must show, using real frames where possible:
  - The three points of the Problem section first, unsoftened, with the worked example of a frame whose groups differ between the two point sets.
  - One frame's points coloured by group, for a fingertip and a whole-hand frame, in both point sets.
  - The path from the processor to the analysis repository's files, marking where labels are and aren't computed.
  - Why an in-between row has no natural ID, with a merge drawn.
  - The plan phase by phase, in plain words: what changes in which file, which files stay untouched.
  - What this will and won't change. It changes no velocity and no depth.
  - Anything in this plan you think is wrong, unclear or contradicted by the code. Don't hide disagreement.
- [ ] One tab per open decision, numbered 1 to 9 as in "Not decided", using the skill's question format.
- [ ] Tell Basil the absolute path and **stop**. Implement only after he replies, and apply his answers to this plan first.

**Files modified:** none in this repository.
**Dependencies:** none.

### Phase 1: Labelling function, file format and tests
**Goal:** the function and file exist and are proven, with no data touched.

- [ ] Labelling function, importing `cluster_points`. Raise on a row count that differs from the cell's point count.
- [ ] `contact_group_ids_io.py`: atomic write; the reader raises on an unknown schema, version, column, dtype or metadata value. Non-negative IDs, contiguous 0 to k-1 within each frame, unique on `(frame_index, point_index)`, `point_index` contiguous from 0 within each frame.
- [ ] Tests under `code/tests/`; see "Testing".

**Files modified:** new labelling module, new `contact_group_ids_io.py`, new test file.
**Dependencies:** Phase 0 approval.

### Phase 2: Task, run on one block, outside the data folders
**Goal:** the task works end to end, and nothing else moves.

- [ ] Add the task script, the entry in `preprocess_workflow_kinect_auto.py`, and the DAG entry in `configs/preprocess_workflow_kinect_auto_dag.yaml`, with required parameters. Check `configs/_dag_templates/` for a copy to keep in step.
- [ ] Run on one fingertip block and one whole-hand block, writing to `F:\GitHub\touch_projects\figure_review_2026-10-05\contact_group_ids_plan_understanding\trial_run\`.
- [ ] Confirm `should_process_task` reports `unify_processed_data` and later stages up to date with the new file present.
- [ ] Report per-block time and send Basil the result.

**Files modified:** new task script, `code/scripts/preprocess_workflow_kinect_auto.py`, `configs/preprocess_workflow_kinect_auto_dag.yaml`.
**Dependencies:** Phase 1.

### Phase 3: Run with the depth plan's rerun
**Goal:** new files on disk from the one shared run.

- [ ] State the estimated time and ask before rerunning any session.
- [ ] Merge into the depth branch as in "Sequencing". Confirm the head commit.
- [ ] Before that rerun, record a checksum of every kinematic file's `contact_points` column and `frame_index`, for the 11 neurons.
- [ ] Run `label_contact_groups` straight after `compute_somatosensory_characteristics`, 1 worker at Idle unless Basil says otherwise.
- [ ] Compare the `contact_points` checksums after the rerun. If any block differs, stop and tell Basil: it means the depth change moved the contact points, against what the depth plan promises. Do not paper over it.
- [ ] Confirm every file present before the task, other than what the depth rerun itself rewrites, is unchanged.

**Files modified:** none beyond the merge.
**Dependencies:** Phase 2; depth plan Phase 3; Basil's go-ahead.

### Phase 4: Handover
**Goal:** the analysis repository knows what it can read, and the claim is checked on all neurons.

- [ ] Check, read-only, on **every contact frame of all 11 neurons**: stored IDs give the same partition as the analysis repository's `groups_of` (`gc1_compute.py:52-65`) on the same cell. Report per neuron × contact type. Report whether the numbering also matches; it should, and a difference in numbering alone isn't a failure. Any partition mismatch stops the handover. Only ST18-01 has been checked before, and only by a sample.
- [ ] Report, for information, the same comparison against the stage's points, per neuron × contact type. It is expected to differ.
- [ ] Hand over, written in this plan's closing note:
  - Exact column name and file name rule.
  - Definition: per frame, unique only within a frame, numbering follows point order, no meaning across frames. Morphed rows have no ID.
  - Which join: `(block, frame_index, point_index)` against the `contact_points` cell. Not the parquet's `row`.
  - The sessions and blocks run, by name, and the commit.
  - Items for the analysis repository, which this plan does not do: a reader for the new file; contact speed swapping `groups_of` for it; a check that `source_sha256` matches. Its existing strict parquet readers need no change for this plan.
- [ ] Add the file to `docs/development/knowledge-base/note-somatosensory-units-and-calculations.md`, or the note Basil prefers, and to `code/src/postprocessing/contact_interpolation/README.md` as a pointer: the morph's labels are not these.

**Dependencies:** Phase 3.

---

## Testing

- **Known-answer clustering:** the two patches and speck above, in all three orders, with the exact labels. All specks gives one group. Points exactly 4 mm apart join. Slightly over 4 mm, with enough points, split. Empty cell gives no rows.
- **Deterministic:** the same real block in two separate processes, with different `PYTHONHASHSEED`, gives identical label values. Also a permuted input gives the same partition.
- **Stays in step:** imported function is the real `cluster_points`; parameters equal the postprocess DAG's.
- **Reader refuses:** wrong version, extra column, wrong dtype, a gap in `point_index`, a missing metadata key.
- **Existing files byte-identical:** checksums of the block's folder before and after, on one block, then all sessions.
- **Stale check:** with the new file present, later stages stay up to date; a deleted new file reruns only this task.
- **Real data:** one fingertip and one whole-hand frame read by eye, coloured by group.

## Rollback

Everything is additive: delete the `*_contact_group_ids.parquet` files, remove the task, its DAG entry and the new modules. No existing column or file depends on them. The depth rerun's rollback is the depth plan's concern; see tab 9.

## Working rules

- Commits authored solely by Basil Duvernoy <basil.duvernoy@gmail.com>. Never append a `Co-Authored-By:` trailer. Commit or push only when he asks.
- Fail-fast: no fallbacks, defaults or silent degradation, including in scratch scripts. Follow this repository's `CLAUDE.md`.
- Keep total workers across jobs to about 12 of 16 cores, at Idle priority. Open no window unless Basil asks. Never use the Write tool on an `.html` file, because a hook opens a browser tab.
- Explain in plain words with worked numbers and pictures. Give absolute paths. Say "neuron × contact type", and "overlap/overlapping", not "leak". Make no statements about kinds of neuron. Don't state design choices as settled unless this plan's "Decided" list does.
- Do not edit the analysis repository. Read it only.
- This plan is a proposal. Numbers marked `[R]` come from reports: verify any you rely on. Numbers marked `[V]` were checked once on a sample where the text says so.
