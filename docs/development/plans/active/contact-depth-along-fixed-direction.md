# Plan: Contact depth per forearm vertex, measured along the forearm's mean normal

**Created:** 2026-11-03
**Author:** Basil Duvernoy
**Status:** Approved by Basil 2026-11-03 for automatic implementation and rerun, with no review stops. Phases 1 to 3 done on this branch; Phase 4 (the shared rerun) waits for `contact-group-ids-stored.md`. Results: `F:\GitHub	ouch_projectsigure_review_2026-10-05\depth_force_investigation_2026-11-03\contact_depth_comparison\README.md`
**Base Branch:** `feature/contact-features-1khz` (verify first, see "Which code made the data")
**Branch:** `feature/contact-depth-fixed-direction`
**Refines:** `docs/development/plans/pending/hand-side-contact-detection.md` (2026-03-11, never built). Read it; it holds the earlier reasoning and code sketch. Its ray from each hand vertex does not apply here: this plan uses one value per forearm vertex.
**Shares its rerun with:** `docs/development/plans/pending/contact-group-ids-stored.md`. Read its "Sequencing against the depth plan" and "Rerun safety": one rerun, not two, and a rerun through interpolation would overwrite existing merged files, against Phase 4 here.

---

## Read this first

Phase 0 is closed. Do not rebuild or edit its page. Basil approved implementation and the rerun on 2026-11-03 and is away: do not stop for review. Where this plan leaves a proposal, use it and report it in the handover.

If this plan and the code disagree, trust the code, say so to Basil, and do not work around it.

---

## Overview

**What:** add one contact depth value per touched forearm vertex, measured along the forearm scan's mean normal, next to the current depth.
**Why:** the current depth stops following the hand above about 5 mm, because of how it is defined.
**How:** prototype on stored hand and forearm files, compare against current depth on real frames, and only then integrate as new columns.

### Definition

For each frame:
- **Touched vertices:** the existing contact patch from `signed_contact_depth_mm`, unchanged.
- **Direction `n`:** the unit mean of all the scan's vertex normals, over the whole scan, not cropped to the hand. It faces the camera; raise if it does not. It is one direction per scan, so it changes only when the scan changes. This is the "mean normal" of the Phase 0 page (`understanding_src\geom.py`, `Scan.mean_n`).
- **Depth at touched vertex `p`:** follow the ray from `p` along `-n`, going behind the skin. It passes through a hand solid (an enter-and-leave pair of hand surfaces; if `p` is already inside the hand, the first surface met is the leaving one) and carries on across a gap to the next hand solid, as long as that gap is at most `MAX_HAND_GAP_MM`. Depth is the distance from `p` to the last leaving surface reached. A larger gap ends the search, so hand parts further away, such as a thumb on the far side of the arm, do not count.
- **`MAX_HAND_GAP_MM`:** 5 mm, a named constant (working proposal; the value is Basil's to change). It is meant to bridge neighbouring fingers. Report the effect of 2, 5 and 10 mm on real frames.
- **No value:** if the ray meets no leaving surface, as can happen on an open-shell hand, the vertex gets an explicit no-value marker, counted per frame. A later solid with no leaving surface ends the search at the last complete one, and is counted. Never fill silently.

**The output is one value per touched forearm vertex, index-aligned with the patch's `points`.** No value is ever computed for or stored on a hand vertex. Rays are tested against the hand's triangles, so the hit point can be anywhere on a triangle and doesn't need to reach a hand vertex.

### Implausible-geometry flag

One per-frame flag column, plus a column giving the reasons, so that downstream analysis can exclude frames. Flagged frames keep their values; nothing is altered or removed. Reasons, with thresholds as named constants (working proposals, Basil's to change):
- **Finger under the skin:** on the deepest line, the hand's top surface lies more than 2 mm behind the skin.
- **Pose jump:** a hand vertex moves more than 20 mm between consecutive frames.
- **Depth past the limit:** the frame's depth exceeds 40 mm.

The new depth **flags** past these limits and does not raise, because such frames exist in real data (readings up to 564 mm). Raising stays for what is broken: non-finite values, inverted winding. The existing 200 mm bound on `signed_depth_mm` stays as it is. Report flagged shares per neuron × contact type.

### Frame number

The 1 kHz column and the per-touch mean need one number per frame, so add a per-frame column: the maximum of the frame's field, as `contact_depth` is. Working proposal; the field remains the primary output.

### Relation to the literature

This is the interference field of contact mechanics, and its maximum is the directional penetration depth. The research prototype (`interference()` in `depth_collision_methods_research\cand.py`) computes the same quantity on a 1 mm grid. This forearm-vertex version has not been computed yet.

## Problem

Current definition, in `code/src/preprocessing/motion_analysis/tactile_quantification/model/contact_depth_field.py`:
- Line 235: `scene.compute_signed_distance(t_terrain_verts)`, with the scene built from the **hand** mesh and **forearm** vertices as queries (lines 19 to 21). This gives each forearm vertex's distance to the nearest hand surface, in any direction.
- Lines 116 to 123: a frame's depth is the largest such value.

A point inside a finger cannot be further from the finger's surface than its half-thickness, however deep the finger goes. Measured on real frames, fingertip:

| Hand model past the scan, mm | 1.5 | 3.5 | 5.5 | 6.8 | 8.8 | 10.6 | 12.7 |
|---|---|---|---|---|---|---|---|
| Depth reported, mm | 2.4 | 4.5 | 5.5 | 5.9 | 6.4 | 6.7 | 7.0 |

Past about 5 mm, 1 mm more of hand reads about 0.2 mm on a fingertip and 0.07 mm on a whole hand. Half of fingertip frames are past 5 mm. Sources are under `F:\GitHub\touch_projects\figure_review_2026-10-05\depth_force_investigation_2026-11-03\`: `README.md` and `tables\frames_depth_vs_pen.csv`, `transfer_curve.csv`, `transfer_slope_at_deepest_frame.csv`. "Hand model past the scan" there comes from the prototype `code\s09_hand_penetration.py`, so it is not an independent reference.

## History

| Period | Method | Commit |
|---|---|---|
| 2024-10-31 to 2025-12-01 | Each hand vertex to its nearest forearm point, counted if below the skin; depth is the mean | `7fcedb1`, `1bc453c49`, `c047112` |
| 2025-12-01 to now | Each forearm vertex to its nearest hand surface; depth is the maximum | `8e31045`; moved into its module by `c8ba247` |
| Plan, 2026-03-11, not built | A ray from each hand vertex along the forearm's mean outward normal; depth is the longest hit distance | `99d46c1` |

Basil recalls depth applying "only vertical to the camera viewpoint", with no search for the closest vertex. A full history scan found no committed code doing that. Details: `F:\GitHub\touch_projects\figure_review_2026-10-05\depth_force_investigation_2026-11-03\depth_history_check\README.md`.

## What is decided and what is not

**Decided by Basil:**
- The nearest-surface ("sphere") measure is not what depth should be. Depth should be measured along a direction.
- The correction belongs in this repository, not the analysis repository.
- Depth and contact area are always two separate dimensions.
- Depth is one value per touched **forearm** vertex, not per hand vertex (2026-11-03).
- The direction is the forearm scan's mean normal (2026-11-03).
- Touched vertices are the existing contact patch; a fully sunk finger stays unmeasured and is flagged (2026-11-03).
- The ray passes across gaps between hand solids, up to a maximum gap (2026-11-03).
- An implausible-geometry flag is added (2026-11-03).

**Not decided: these are the plan's working proposals, and Basil may change them:**
1. How the per-frame number summarises the field. Proposal in "Frame number". The "5 deepest vertices" rule and the prototype's 2 mm sideways rule belonged to the hand-vertex version and are not part of this definition.
2. The values of `MAX_HAND_GAP_MM` and the flag thresholds.
3. Whether contact **area** also changes. The 2026-03 plan claims forearm-side area shrinks at deep penetration (only an "entry ring" of triangles). **This plan keeps area unchanged.** Check the claim on real frames in Phase 2 and report it, because area is a leading dimension downstream.
4. Whether the new depth replaces `contact_depth` or sits beside it. This plan adds a new column.

## Goals

### In scope
1. A pure function computing the depth at each touched forearm vertex along a given direction, from a hand mesh and a forearm mesh, plus a function computing the scan's mean normal.
2. A comparison of this depth against current depth on real frames, without touching pipeline outputs.
3. After Basil's review: integration as new columns, and a rerun.

### Out of scope
- Force or pressure estimation: no force sensor exists. A monotonic transform of depth adds no information about force.
- Soft-tissue deformation, or a non-rigid hand or forearm.
- Changing how hand keyframes or hand pose are fitted. A separate finding: in ST18-01 block 14, contact area falls from 2441 to 1045 mm² and depth from 8.4 to 7.3 mm when the keyframe switches at frame 2059, under the same label. Report any similar effect you see; don't fix it.
- Velocity, and the analysis repository's stages. The per-touch mean of depth is computed there, in `export_touch_features.py`. Do not edit that repository.
- ST18-01 per-block forearm scans.

## What this is not expected to do

Be honest about this when reporting. On current evidence, a better depth fixes millimetre meaning, not the separation of instructed forces. For light against strong, with the same hand type and speed, the chance a strong touch reads deeper is 0.80 with stored depth and 0.76 with the hand-side prototype. That figure measures agreement with intent, so it isn't the criterion for "better". The hand and the scan stay rigid, so any value remains overlap of models, not how far the skin was pressed.

## Known difficulties to design for

- **Whole hand.** The hand-side prototype gave outliers: 105 of 2441 valid whole-hand touches above 20 mm, single frames up to 129 mm. 97 of the 105 are in ST16-05 × stroke (67 of 653) and ST18-04 × tap (30 of 33). A flat hand on a curved arm overlaps without indenting that far. Whole-hand overlap may not be indentation at all.
- **Rays that miss.** Rays now start from touched forearm vertices, so the scan's edge no longer causes misses. A vertex the current field marks as inside a closed hand must have hand surface on its line. On an open-shell hand the line can pass through a hole or miss, or the first surface met can be back-facing. Count these per frame and per neuron × contact type, and keep them as an explicit no-hit value. Do not fill silently. Hand vertices past the scan's edge now go unmeasured, so report any overlap this hides.
- **Placement, not pressing.** Research on 2026-11-03 suggests much of any reading may be model placement: where the model is deepest, the depth video sees a surface in front of it by 6.3 mm (fingertip) and 16.8 mm (whole hand), and 10.0 mm with the whole hand in the air. Plausible, not proven: no hand mask, and air frames are moving hands. See `depth_collision_methods_research\README.md`. No choice of direction fixes this.
- **Bad hand fits.** A ray reading follows them fully. In ST16-05 × stroke the hand pose jumps up to 72 mm in one frame, and the mean-normal reading then reaches 86 mm while stored depth stays near 18 mm. The 200 mm bound does not catch this. Report these frames; do not fix the fit.
- **The forearm mesh.** It is a non-watertight 2.5D surface with steep lateral drop-offs, swapped at set frames within a block. ST18-01 has one scan for all blocks. Between scans, values differ by 1.2 to 4.9 mm per session at touched places, which is larger than the label gap.
- **Hand fit.** The hand's shape is fixed and placed by a best fit to 3 stickers. Its sticker points sit a median 5 to 7 mm from the stickers. For fingertip blocks most of the model is cut away, leaving 124 of 778 vertices, an open shell.
- **Frame rate.** 30 Hz: fast fingertip taps have 2 or 3 contact frames.
- **Coordinate frame.** Check which frame the meshes are in before using a camera axis. Do not assume camera z. In the analysis repository's notes, 5 of 11 forearm scans are in the camera frame; those notes concern a different meshing input, so verify for these meshes.

## Which code made the data

- The data on disk comes from branch `feature/contact-features-1khz` (worktree `F:\GitHub\touch_projects\social-touch-1khz-wt`, head `f479fe6` when this was written), not the `fix/stale-forearm-reference` branch checked out in the main folder.
- The run reports' `source_commit` value `e4c2649` is a hard-coded constant, not the commit that ran. Don't rely on it. Propose a fix to Basil if you confirm this; it's not part of this plan otherwise.
- Replaying `signed_contact_depth_mm` on `handmodel_motion.npz` reproduced stored depth with median error 0 on 527 touches.

Confirm all of this before branching, and state the base you intend to use to Basil. Read `docs/development/knowledge-base/note-somatosensory-units-and-calculations.md` and `note-forearm-icp-registration.md`.

---

## Implementation Plan

### Phase 0: Show your understanding, then stop (closed 2026-11-03)
**Closed by Basil.** He chose the definition above from the page, and further changes to the page were dropped. The page's other open decisions were not answered; those still relevant are under "Not decided". The page stands as last built, unreviewed by a final cold read, so verify any number taken from it: `F:\GitHub\touch_projects\figure_review_2026-10-05\depth_force_investigation_2026-11-03\contact_depth_plan_understanding\contact_depth_plan_understanding.html`. Its rays start at hand vertices, so it does not show this plan's calculation. Do not do the steps below again.

**Goal:** Basil sees what you understood, in pictures, and corrects it before anything is built.

- [ ] Read this plan, the 2026-03 plan, `contact_depth_field.py`, `objects_interaction_processor.py`, the two knowledge-base notes and the investigation's `README.md`.
- [ ] Invoke the `explain-visually` skill. Follow it fully: a subagent builds the page, a fresh subagent does the cold read, and the main session opens it once. Put the page in `F:\GitHub\touch_projects\figure_review_2026-10-05\depth_force_investigation_2026-11-03\contact_depth_plan_understanding\`, not in this repository.
- [ ] The page must show, using real frames where possible:
  - A side view of the current calculation and why it flattens.
  - A side view of what each candidate direction would measure on the same frame, including a whole-hand frame and a ray that misses.
  - Your plan phase by phase, in plain words, with what changes in which file and which output files stay untouched.
  - What you think this will and won't change.
  - Anything in this plan you think is wrong, unclear or contradicted by the code. Don't hide disagreement.
- [ ] One tab per open decision, numbered, using the skill's question format: at least direction, per-frame number, area, new column against replacement, and base branch.
- [ ] Tell Basil the absolute path and **stop**. Implement only after he replies, and apply his answers to this plan first.

**Files modified:** none in this repository.
**Dependencies:** none.

### Phase 1: Pure depth function
**Goal:** one function with no knowledge of files, sessions or config.

- [ ] New module beside `contact_depth_field.py`, under the same purity contract: numpy and Open3D geometry only. Inputs: hand mesh, touched forearm vertices (the existing patch's `points`), direction. Output: one depth per touched forearm vertex, index-aligned with `points`, with a clear value for no hit. Also output the frame's maximum, the no-value count, and what the flag needs.
- [ ] A separate function computing the mean normal from the forearm mesh, as in "Definition". Raise if it does not face the camera.
- [ ] Raise on non-finite vertices, inverted winding or implausible depth, as `contact_depth_field.py` does. No silent fallback for missed rays.
- [ ] Unit tests on synthetic meshes with a known answer: a flat plate and a box pushed in by known amounts, a slope, an open shell where lines miss, a vertex inside a solid and above one, two solids within and beyond `MAX_HAND_GAP_MM` (a body beyond it must not count), and each flag reason. Each touched vertex's reading must equal the known answer.

**Dependencies:** none; Phase 0 is closed.

### Phase 2: Comparison, with no pipeline output touched
**Goal:** numbers and pictures for Basil to review the chosen definition.

- [ ] Run on stored `handmodel_motion.npz` and forearm meshes, across all 11 sessions, or a named subset if it would take over about an hour. Write only under `F:\GitHub\touch_projects\figure_review_2026-10-05\depth_force_investigation_2026-11-03\contact_depth_comparison\`.
- [ ] Controlled push test on real meshes: move the hand by known amounts along the direction and report the reading against the push, for fingertip and whole hand. This checks the code only: a push along the reading's own direction gives slope 1 by construction, so it can't show the definition is physically right.
- [ ] Sampling check: compare each frame's largest forearm-vertex depth against the grid result from `interference()` and the hand-vertex directional reading on the same frames, and explain any gap.
- [ ] Against current depth: reading per frame by hand type; share of lines with no valid hit; outliers per neuron × contact type (the prototype's 2 problem cases must be reported by name); touch-to-touch spread in the same trial; rank agreement with current depth.
- [ ] Check whether the sign of strong minus light reverses anywhere (prototype: 2 of 22, 0 of 22 for stored). Report; it isn't a pass or fail.
- [ ] Check the area claim from the 2026-03 plan on real frames: does forearm-side area fall as penetration grows?
- [ ] Write the results to a short `README.md` in that folder. No page and no stop: Basil reads it in the handover. Stop and report only if the code check fails or the readings contradict this plan's definition.

**Success, proposed:** on fingertips, reading against known push has a slope of 1 up to at least 15 mm, as a code check. Lines with no valid hit are counted and explained. Whole-hand outliers are explained or handled by a stated rule. Below about 5 mm, the difference from current depth is explained.

**Dependencies:** Phase 1.

### Phase 3: Integration as new columns
**Goal:** the new depth appears next to the current one. Do this once Phase 2's code check passes.

- [ ] Call the function from `objects_interaction_processor.py`. Keep `contact_depth` and the signed depth field unchanged. Store the new depth per touched forearm vertex beside `signed_depth_mm` in `*_contact_depth_field.parquet`, in a new column with a clear name. Add the per-frame depth, flag and reason columns to the frame output, and update `empty_structure()`.
- [ ] Check what reads these files, read-only: `core/objects_interaction_controller.py`, `code/scripts/_4_merging/merge_neural_and_kinect_data.py`, `code/src/merging/contact_depth_field_series.py`, `code/src/postprocessing/contact_interpolation/`. The 1 kHz column must carry the new depth the same way, or say what it would need.
- [ ] Test that existing columns stay byte-identical on one block.

**Dependencies:** Phase 2's code check.

### Phase 4: Rerun and handover
**Goal:** new columns on disk, and what the analysis repository needs to know.

- [ ] Rerun only after both this plan and `contact-group-ids-stored.md` are implemented: one rerun, not two. Basil approved the rerun on 2026-11-03.
- [ ] Before the rerun, copy every existing output file the rerun can overwrite to a backup folder outside the repository, with a manifest of sizes and hashes and a rollback command. Verify the copy before starting. Existing outputs may be rewritten only with this backup in place.
- [ ] Verify on all sessions that `contact_depth` is unchanged. Hand over: the new column's name, its definition, the sessions run, and the commit. The analysis repository then rebuilds its boxes, perimeters and curves, which takes about 1 to 1.5 hours; that isn't part of this plan.
- [ ] Update `docs/development/knowledge-base/note-somatosensory-units-and-calculations.md` with the definition and why it changed. Mark the 2026-03 plan as superseded or keep it for its area work, as Basil decides.

**Dependencies:** Phase 3.

---

## Testing

- Unit: Phase 1's known-answer meshes.
- Regression: existing columns byte-identical on one block, then all sessions.
- Real data: the controlled push test, read by eye on at least one fingertip and one whole-hand frame.

## Rollback

Everything is additive: remove the new column and its call. Existing columns and files stay as they are.

## Working rules

- Commits authored solely by Basil Duvernoy <basil.duvernoy@gmail.com>. Never append a `Co-Authored-By:` trailer. Commit or push only when he asks.
- Fail-fast: no fallbacks, defaults or silent degradation, including in scratch scripts. Follow this repository's `CLAUDE.md`.
- Keep total workers across jobs to about 12 of 16 cores, at Idle priority. Open no window unless Basil asks. Never use the Write tool on an `.html` file, because a hook opens a browser tab.
- Explain in plain words with worked numbers and pictures. Give absolute paths. Say "neuron × contact type", and "overlap/overlapping", not "leak". Make no statements about kinds of neuron. Don't state design choices as settled unless this plan's "Decided" list does.
- This plan is a proposal, written from an investigation's reports. Its numbers come from those reports: verify any you rely on.
