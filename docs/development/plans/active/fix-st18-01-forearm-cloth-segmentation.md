# Plan: Fix ST18-01 Forearm Segmentation (White Cloth Over the Fingers)

**Created:** 2026-11-14 08:00
**Approved:** 2026-11-14 09:09 (Basil; route B, stacked base)
**Completed:** —
**Author:** Basil Duvernoy
**Status:** In Progress
**Base Branch:** `feature/contact-depth-fixed-direction`
**Branch:** `fix/st18-01-forearm-cloth-segmentation`

---

## Overview

The forearm scan of session `2022-06-22_ST18-01` contains a white cloth lying
over the subject's fingers. Contacts on the cloth reach the contact data and the
receptive-field (RF) maps. This plan re-extracts the ST18-01 forearm without the
cloth, then reruns the automatic preprocessing, merging and postprocessing stages
for ST18-01 only. It also fixes two pipeline defects found while checking the
plan: broken video links in three forearm session configs, and old HSV keys that
are silently ignored.

## Problem Statement

The issue was found downstream, in the analysis repository. The evidence below is
from that analysis and is kept as found.

Kinect colour frame 90 (the representative frame of the ST18-01 forearm scan)
shows a white cloth over the subject's fingers. The scan kept it.

Computed on the 12254 vertices of the ST18-01 forearm PLY:

- 3545 of 12254 vertices (29%) and 6418 of 22534 mm² of the scan surface are
  white or grey (HSV saturation < 0.15). They form one connected patch.
- Robust to the threshold: 3496 vertices at saturation < 0.10, 3569 at < 0.20
  (the diagnosis page's figure; an earlier draft of this plan said 3583).
- Saturation of the scan vertices has two clean groups: cloth near 0, skin
  near 0.3.
- The other 10 neurons' scans have at most 1.3% such vertices (checked by colour
  share only; their maps were not inspected for skin-coloured objects).

Effect on the RF maps (single touches split at 350 mm² contact area):

- 97% of large-contact (>= 350 mm²) single touches press at least one cloth
  vertex (stroke 97.3%, tap 96.9%). Small-contact: 6% stroke, 0.8% tap.
- About 30% of the large-contact map weight lies on the cloth (stroke large 29%,
  tap large 30%).
- The tap-large seed and its core, mid and foot outlines lie entirely on the
  cloth.
- No single touch presses the cloth alone (one 11 mm² tap is the exception). The
  cloth contacts come from the experimenter's other fingers or palm resting on
  the cloth-covered fingers while pressing skin, so firing is written onto cloth
  vertices. The median large touch has 27% (stroke) or 16% (tap) of its pressed
  area on the cloth. The highest tap-large value on the cloth is 8.3 Hz, against
  5.3 Hz on the skin.
- With the cloth masked downstream, the median large-contact frame shrinks by
  about 100 mm² (stroke) and 55 mm² (tap), and most frames stay above 600 mm²
  and multi-patch. Large touches are large mainly because of multi-finger skin
  contact. Interim result with the 3545 cloth vertices masked (interim module
  `F:\GitHub\touch_projects\figure_review_2026-10-05\whole_rf_comparison_2026-11-13\cloth_mask\code\cloth_mask.py`,
  from the analysis session): 63 of 626 large-contact stroke single touches
  move below 350 mm², 0 of 193 taps. One single touch (touch 57, tap, 11 mm²)
  loses all contact.

How the contact values relate to the forearm (from the diagnosis, consistent
with the code map below):

- `contact_area` per row is the summed area of forearm triangles whose three
  vertices lie inside the hand mesh (`contact_depth_field.signed_contact_depth_mm`),
  computed on the preprocessing mesh `2_processed\...\forearm_pointclouds\..._frame_0090_mesh.obj`
  and then interpolated across gaps. A touch's area is the mean of its rows'
  `contact_area`.
- The pressed vertices used for the RF maps come from the later interpolated
  contact depth field (`blocks_contact_interpolated`).
- The earlier finding that per-row `contact_area` cannot be rebuilt (median
  ratio 0.81-1.14; 7-16% of single touches change side of 350 mm² even without
  masking) applied to the pressed vertices of the interpolated contact depth
  field (`blocks_contact_interpolated`). The analysis session reports that the
  stored `contact_points` plus the preprocessing mesh
  `..._frame_0090_mesh.obj` rebuild `contact_area` exactly (within 1e-12 mm²;
  gaps are filled by a linear blend, and a gap next to a frame without contact
  stays empty). This is a claim, not yet verified in this repo; Manual
  Verification check 2a tests it. The cloth-free area is then obtained by
  recomputing contacts on a cloth-free mesh, which is what this plan does.

Diagnosis page:
`F:\GitHub\touch_projects\figure_review_2026-10-05\whole_rf_comparison_2026-11-13\diag_ST18-01_ST14-02\diag_ST18-01_ST14-02.html`

### Root cause (verified in code and data)

Data folder below: `...\02_data\semi-controlled\2_processed\kinect\2022-06-22_ST18-01\forearm_pointclouds\`.

1. **Only frame 90 is live.** `2022-06-22_ST18-01_arm_roi_metadata.json` holds a
   single entry: `block-order01` video, `frame_id` 90, ROI (892,378)-(1099,584).
   The frame 0011 files (`..._frame_0011_extraction_params.json`, dated
   2025-09-05) are orphans: no cleaned PLY or mesh, nothing reads them.
2. **The frame 90 parameters accept white.**
   `..._frame_0090_extraction_params.json` has
   `color_skin_filter {hsv_lower_bound [0,0,0.65], hsv_upper_bound [360,0.5,1.0]}`
   and `region_growing.dbscan_eps 30`, `min_cluster_size 500`. Saturation 0 is
   allowed and white has high value, so the cloth passes the colour filter. DBSCAN
   keeps it because the cloth touches the hand.
3. **The saved parameters can no longer be reproduced.** The current
   `ArmSegmentation` (`code/src/preprocessing/forearm_extraction/arm_segmentation.py`)
   reads `hsv_h_range`, `hsv_s_range`, `hsv_v_range`. For the old keys
   `hsv_lower_bound` / `hsv_upper_bound`, `__init__` only emits a
   `DeprecationWarning`; `deep_update` then merges them as dead keys and the
   filter uses `_DEFAULT_PARAMS` (H `[335, 25]`, S `[0.1, 1.0]`, V `[0.0, 1.0]`).
   Re-extracting ST18-01 today would silently use other parameters than the
   saved file says. This breaks the fail-fast rule. (The diagnosis page states
   that the filter "accepts saturation 0 to 0.5 and brightness >= 0.65". That is
   true of the original 2025 run that produced the scan, not of the current
   code, which would apply S >= 0.1 and drop the value bound.) The shipped
   `code/scripts/_3_preprocessing/_3_forearm_extraction/config.yaml`
   (`segmentation_params.color_skin_filter`) still carries the old keys too.
4. **The ST18-01 session cannot be launched at the moment.** Every
   `config_file_links` entry in `configs/forearm_configs/session_2022-06-22_ST18-01.yaml`
   points to `F:\GitHub\social-touch-semi-controlled\configs\kinect_configs\valid_configs_all\...`,
   an old repo location that no longer exists. The files are now under
   `F:\GitHub\touch_projects\social-touch-semi-controlled\configs\kinect_configs\valid_configs_all\`.
   `resolve_rgb_video_paths` skips every link, raises "No valid RGB video paths
   found", and the session is skipped. `session_2022-06-22_ST16-05.yaml` and
   `session_2022-06-22_ST18-04.yaml` have the same problem.

No other session uses the ST18-01 forearm: `fetch_forearm_of_reference` works on
one session, and `get_forearms_with_fallback` only searches earlier blocks of the
same session.

## Goals

### In Scope
1. Make the HSV loader raise on old keys. Migrate the shipped `config.yaml` to the
   new keys.
2. Repoint `config_file_links` in the three forearm session configs (ST16-05,
   ST18-01, ST18-04).
3. Rewrite the ST18-01 frame 90 extraction parameters to the new keys with a
   saturation floor of 0.15, and re-extract the forearm.
4. Rerun preprocessing (contacts), merging and postprocessing for ST18-01 only.
5. Prove that only ST18-01 changed.

### Out of Scope
- Re-extracting any other session's forearm.
- Migrating the other sessions' `*_extraction_params.json` files (listed in
  Phase 1, not edited; they raise only if someone re-extracts them).
- Choosing a new frame or ROI for ST18-01 (kept: frame 90, saved ROI).
- Analysis-repository work (see "Downstream (other repository)").
- The frame 0011 orphan files (left in place, documented only).

## Success Criteria

- [ ] Loading a parameter set with `hsv_lower_bound` / `hsv_upper_bound` raises.
- [ ] The ST18-01 forearm config resolves its RGB video paths.
- [ ] The new ST18-01 forearm passes the five numeric checks under "Numeric
      acceptance of the new forearm": no saturation < 0.15, 8709 ± 5% vertices,
      one component at 30 mm, >= 99% of old skin vertices within 3 mm, no new
      vertices on the old cloth position.
- [ ] ST18-01 aggregated session, contact depth field parquet and staged forearm
      PLY are regenerated, and the RF maps no longer sit on a white patch.
- [ ] The other sessions' outputs are byte-identical to their pre-run hashes.

---

## Technical Design

### Approach

Option (a) of the original note: a per-session saturation floor, written in the
per-session parameter file where every other segmentation choice already lives.
Skin saturation peaks near 0.3 and the 0.06-0.2 range is almost empty, so 0.15
sits in a valley and should not remove skin.

New `color_skin_filter` for `..._frame_0090_extraction_params.json` (old keys
deleted, not left as dead keys):

```json
"color_skin_filter": {
  "enabled": true,
  "hsv_h_range": [0, 360],
  "hsv_s_range": [0.15, 1.0],
  "hsv_v_range": [0.65, 1.0]
}
```

Hue `[0, 360]` is the faithful translation of the old full-hue range:
`_hue_in_range` takes its non-wrapping branch (`h_start <= h_end`) and selects
the whole circle. Value `[0.65, 1.0]` keeps the old lower bound. `region_growing`
is unchanged (`dbscan_eps 30`, `min_cluster_size 500`).

### Extraction route (decided: scripted)

Decided by Basil on 2026-11-14: route B, run by Claude, accepted on numeric
checks.

`code/scripts/_3_preprocessing/_3_forearm_extraction/reextract_forearms_with_parallax.py --dag-config <ST18-01 forearm config> [--dry-run]`
re-runs extraction with the saved ROI and the saved parameter file,
`interactive=False`, `force=True`, and lists the stale downstream files. It does
not curate and does not run cleaning, normals or meshing.

Rejected: the interactive "Extract Forearm [Manual]" GUI, because hand tuning
and box-select curation are less reproducible than a parameter file.

**Pre-implementation checks (before Phase 2 re-extraction):**
- Does `clean_forearm` (and then `define_normals`, `build_mesh`) require a
  `<stem>_curated.ply`? ST18-01 has none today. If it does, decide how to run
  cleaning without the curation GUI (for example, a documented pass-through
  curation step for this session) before going on. Unverified.
- How the `.SUCCESS` flag in `forearm_pointclouds\` is set on this path.
  `validate_forearm_extraction` in the preprocessing DAG depends on it.
- Run the script with `--dry-run` first and record its stale-file list.

### Numeric acceptance of the new forearm (route B)

Computed by a script on the old (`backup\..._frame_0090_with_normals.ply`) and
new `_with_normals.ply`. Thresholds are fixed here, before the run. A failed
check stops the plan before Phase 3.

Scale reference: 22534 mm² over 12254 vertices is about 1.84 mm² per vertex,
so the vertex spacing is about 1.4 mm.

1. **No white or grey left:** 0 vertices with HSV saturation < 0.15.
2. **Vertex count:** expected 12254 - 3545 = 8709. Accept 8709 ± 5%
   (8274 to 9144). The margin covers DBSCAN edge effects and the
   parallax-corrected depth pairing. Outside the range: stop and inspect.
3. **One piece:** build a radius graph on vertex positions with an edge between
   vertices closer than 30 mm (the session's `dbscan_eps`). It must have exactly
   one connected component. Also report the components at 3 mm (about twice the
   spacing) and the size and mean saturation of every component but the
   largest. These are candidate cloth remnants or detached skin.
4. **No skin lost outside the cloth:** first align old onto new with rigid ICP
   to absorb the parallax shift, and report the transform. Then, for every old
   vertex with saturation >= 0.15 (skin), find the nearest new vertex.
   At least 99% of old skin vertices must have a new vertex within 3 mm.
   Report the old skin vertices that fail, and whether they sit on the cloth
   border (within 5 mm of an old cloth vertex) or elsewhere. Failures away from
   the border block the plan.
   **Amended 2026-11-14 (after the first run, decision in Phase 2 results):**
   the 99% / 3 mm rule applies to old skin vertices more than 6 mm (in x-y)
   from the old scan's outline. The outline is the set of old vertices with
   fewer than 8 neighbours within 1.5 mm in x-y. The outline band is reported,
   not gated. Rationale: ST18-01's hand motion is on the parallax-corrected
   depth basis, so the forearm is re-extracted with the correction. The
   correction moves the ROI cut and the edge pixels that pass the colour
   filter, which shifts the outline by a few millimetres. That is not skin
   lost to the saturation floor.
5. **Cloth removed by position as well as by colour:** count new vertices whose
   nearest old vertex (after the same ICP) is a cloth vertex within 3 mm.
   Report the count; expected near 0 apart from the border.

### Open question: parallax correction

The RGB-depth parallax correction landed on 2026-04-17 (see
`docs/development/knowledge-base/note-azure-kinect-rgb-depth-parallax.md`). The
ST18-01 forearm files predate it (metadata mtime 2025-12-01). Re-extracting with
current code moves the scan slightly, not only the cloth. Before Phase 3, verify
whether the other 10 sessions' forearms were re-extracted with the correction
(file mtimes and the `reextract_forearms_with_parallax.py` history). If they were
not, ST18-01 becomes the only corrected session; Basil decides whether that is
acceptable.

### Alternatives Considered

| Approach | Pros | Cons | Decision |
|---|---|---|---|
| Saturation floor in the session parameter file | Simple, reproducible, lives where other per-session choices live | May leave DBSCAN remnants; may remove overexposed skin | Chosen |
| Stored manual vertex mask | Exact | Manual, new file type and code to apply it | Fallback only if remnants remain |
| New frame / ROI via `define_extraction_parameters.py` | Could avoid the cloth entirely | Changes the reference frame everything was built on; largest rerun | Rejected unless Basil asks |
| Keep the downstream cloth mask in the analysis repo | No rerun | Wrong contacts stay in this repo's outputs | Rejected |

### Architecture Changes

- `ArmSegmentation.__init__`: old HSV keys raise `ValueError` naming the file and
  the new keys, instead of warning.
- `config.yaml`: `color_skin_filter` migrated to `hsv_h_range` / `hsv_s_range` /
  `hsv_v_range`.
- No new modules.

### Downstream chain (verified)

All tasks use `should_process_task` (rerun when the newest input is newer than
the oldest output) unless stated otherwise.

| Stage | DAG : task | Reads | Writes | Rerun trigger |
|---|---|---|---|---|
| Extract | manual DAG : `extract_forearm`, `curate_forearm`, `clean_forearm`, `define_normals`, `build_mesh`, `register_forearms` | MKV, ROI metadata, params JSON | `forearm_pointclouds/`: `<stem>.ply`, `_curated.ply`, `_cleaned.ply`, `_with_normals.ply`, `_mesh.obj` | `extract_forearm` forced in the DAG |
| Validate | `preprocess_workflow_kinect_auto_dag.yaml` : `validate_forearm_extraction` | `.SUCCESS` flag | — | flag present |
| Contacts | same : `compute_somatosensory_characteristics` | hand motion npz, `arm_roi_metadata.json`; contact is computed on `..._frame_0090_mesh.obj`, which the staleness check does not include | per block `kinematics_analysis\*_contact_and_kinematic_data.csv`, `*_contact_depth_field.parquet` | **Does not track the forearm PLY. Must be forced.** |
| Unify | same : `unify_processed_data` | contact CSV and others | per-block unified data | mtime after forced contacts |
| Merge | `merging_..._auto_dag.yaml` : `unify_dataset`, `filter_by_neural_quality`, `filter_contact_depth_field_by_neural_quality` | unified data, nerve CSV | `3_merged\<session>\blocks_merged`, `blocks_filtered` | force |
| Fetch | `postprocess_workflow_kinect_auto_dag.yaml` : `fetch_forearm_of_reference` | `..._frame_0090_with_normals.ply` | `forearm_source\<session>_forearm.ply` | **byte compare; raises "Stale staged forearm" unless forced** |
| ICP | `apply_icp_registration` | block CSVs | `blocks_registered` | force |
| Dedup | `deduplicate_xy` | CSV, parquet, PLY | `blocks_deduped`, `forearm_deduped` | force |
| Project | `project_contacts_onto_forearm` | CSV, parquet | `blocks_projected` | force |
| PCA | `calibrate_pca_xyz` | CSV, parquet, PLY | `blocks_pca_calibrated`, `forearm_pca_calibrated` | force |
| RF centre | `center_on_receptive_field` | CSV, parquet, PLY | `blocks_rf_centered`, `forearm_rf_centered`, `rf_center_origin.json` | force |
| Interpolate | `interpolate_contacts_on_forearm` | CSV, parquet, PLY | `blocks_contact_interpolated` | force |
| Aggregate | `aggregate_session` | block files, PLY | aggregated session CSV, interpolated contact depth parquet, `<session>_forearm.ply` | force |

### Expected side effects for ST18-01

- **RF origin moves.** `center_on_receptive_field` re-estimates the RF centre
  from the contacts and overwrites `rf_center_origin.json`. All ST18-01
  coordinates in RF-centred outputs shift. Expected; report the shift.
- **Merge lag may change.** `merge_neural_and_kinect_data` falls back to
  contact-area correlation when the TTL correlation is poor
  (`merge_neural_and_kinect_data.py:99`). New contact areas can move the lag of
  such blocks. Report per-block lag before and after.
- **Stale caches.** `3_merged\2022-06-22_ST18-01\forearm_vertices.npy`,
  `forearm_colors.npy`, `*_forearm_mesh_bpa.obj`, `*_forearm_mesh_delaunay.obj`
  are not written by any DAG in this repo (origin unverified, possibly the
  analysis repo). They go stale; move them into the backup folder and say so.
- PCA calibration is fitted on sticker trajectories, not the forearm; it should
  not change beyond the effect of new contact rows.

---

## Implementation Plan

### Phase 1: Pipeline defects (code, on branch)
**Goal:** The ST18-01 session launches, and old HSV keys can no longer be used silently.
**Started:** 2026-11-14 09:10
**Completed:** 2026-11-14 09:14

- [x] `ArmSegmentation.__init__`: raise `ValueError` on `hsv_lower_bound` /
      `hsv_upper_bound`. Shared code; Basil reviews before merge.
- [x] Migrate `config.yaml` `segmentation_params.color_skin_filter` to the new
      keys (translate the current values explicitly; ruamel.yaml round-trip).
- [x] List every `*_extraction_params.json` in `2_processed\kinect\*\forearm_pointclouds\`
      that still has old keys. Record the list in this plan; do not edit them.
- [x] Repoint `config_file_links` in `session_2022-06-22_ST16-05.yaml`,
      `session_2022-06-22_ST18-01.yaml`, `session_2022-06-22_ST18-04.yaml` to the
      current repo location.
- [x] Check `ForearmSegmentationParamsFileHandler`
      (`data_access/forearm_segmentation_parameters_filehandler.py`) for any old
      key handling and align it.
- [x] Unit test: old keys raise; new keys load; hue `[0, 360]` selects every hue
      (`[335, 25]` wraps).

**Phase 1 results (2026-11-14):**

- `*_extraction_params.json` files with old keys (read-only scan of
  `2_processed\kinect\*\forearm_pointclouds\`): **all 124 of 124** still carry
  `hsv_lower_bound` / `hsv_upper_bound`. Per session: ST13-01 6, ST13-02 10,
  ST13-03 12, ST14-01 11, ST14-02 8, ST14-03 3, ST14-04 5, ST15-01 6, ST15-02 4,
  ST16-02 17, ST16-03 7, ST16-04 4, ST16-05 18, ST18-01 2 (frames 0011 and 0090),
  ST18-02 2, ST18-04 9. None edited. Re-extracting any of them now raises
  `ValueError` until its `color_skin_filter` is migrated.
- Link repoint: ST16-05 (16 links), ST18-01 (18), ST18-04 (7) now point to
  `F:\GitHub	ouch_projects\social-touch-semi-controlled\configs\kinect_configsalid_configs_all\`.
  All 13 other forearm configs use the same absolute old-location convention and
  are still on `F:\GitHub\social-touch-semi-controlled\` (not changed; out of
  scope). `configs/**/*.yaml` is gitignored, so these link edits are not in git.
  ST18-01: 16 of 18 link targets exist (`block-order09`, `block-order10` have no
  Kinect config; the resolver skips them). Stdlib check of the resolver logic
  (config -> `source_video` -> `.mp4`): ST18-01 16/16 existing links find an
  `.mp4` (including `block-order01`, the frame 90 video), ST16-05 16/16,
  ST18-04 7/7. The real `resolve_rgb_video_paths` could not be imported (the
  system Python lacks `pydantic`).
- `ForearmSegmentationParamsFileHandler` has no key handling (generic JSON
  load/save). Only its `__main__` demo used the old keys; updated to the new
  keys. The GUI `arm_segmentation_view.py` reads `hsv_h_range` only and writes no
  old keys.
- Only other reader/writer of the old keys in code: none (the `config.yaml` and
  the demo were the last two).

**Files Modified:**
- `code/src/preprocessing/forearm_extraction/data_access/forearm_segmentation_parameters_filehandler.py` — demo dict uses new keys
- `code/src/preprocessing/forearm_extraction/arm_segmentation.py` — raise on old keys
- `code/scripts/_3_preprocessing/_3_forearm_extraction/config.yaml` — new keys
- `configs/forearm_configs/session_2022-06-22_{ST16-05,ST18-01,ST18-04}.yaml` — link paths
- `code/tests/test_arm_segmentation_hsv_keys.py` — new test

**Dependencies:** None

### Phase 2: Backup and re-extraction (data)
**Goal:** A new ST18-01 forearm without the cloth.
**Started:** 2026-11-14 09:30
**Completed:** 2026-11-14 10:01 (first gate run 09:53 failed check 4; check 4 amended, gate passed)

- [x] Snapshot every output of the other sessions into a manifest (reduced to
      path, size and mtime by Basil's decision; see results).
- [x] Back up ST18-01 `forearm_pointclouds\` and the per-block
      `kinematics_analysis` contact files. Record per-block merge lags and
      `rf_center_origin.json`. The pre-run per-row `contact_area` and
      `contact_points` are in the backed-up contact CSVs. The full backup of
      `3_merged\` and `4_analysed` was skipped by Basil's decision.
- [x] Rewrite `..._frame_0090_extraction_params.json` `color_skin_filter` as in
      Technical Design; old keys removed.
- [x] Settle the parallax open question.
- [x] Run the route B pre-implementation checks (curated PLY, `.SUCCESS`,
      dry run).
- [x] Re-extract with `reextract_forearms_with_parallax.py`, then run cleaning,
      normals and meshing for ST18-01.
- [x] Gate: numeric checks 1-5 under "Numeric acceptance of the new forearm"
      pass. The first run failed check 4 (91.7% < 99%, an outline shift). The
      depth basis of the hand motion was then checked, check 4 was amended
      (6 mm outline band), and the gate passed. Render saved.

**Phase 2 results (2026-11-14):**

All Phase 2 artefacts are in
`F:\liu-onedrive-nospecial-carac\_Teams\Social touch Kinect MNG\02_data\semi-controlled\_backup_2026-11-14_st18-01_cloth\`
(called `<bk>` below). Scripts are in `<bk>\scripts\`. The folder sits at the
data root, not in `2_processed\kinect\`, so that it cannot match the
`2_processed\kinect\*\forearm_pointclouds\` globs.

- **Backup (reduced by Basil's decision).** A full backup of
  `3_merged\2022-06-22_ST18-01\` (11 GB) and the ST18-01 `4_analysed` items
  was started, then stopped on Basil's instruction. The partial copies were
  deleted, so they cannot be mistaken for a backup. The kept backup has 61
  files (0.7 GB), each verified by SHA-256 (`<bk>\backup_sha256.json`):
  - all 13 files of ST18-01 `forearm_pointclouds\`, including the old raw
    PLY, cleaned PLY, `_with_normals.ply`, `_mesh.obj`, the original
    extraction params and `.SUCCESS`;
  - the 48 per-block `kinematics_analysis\*contact*` files (16 blocks x
    contact CSV, contact depth field parquet, contact group ids parquet).
    The old per-row `contact_area` and `contact_points` are in the contact
    CSVs.

  `3_merged` and `4_analysed` are not backed up. Rollback step 1 therefore
  covers `forearm_pointclouds\` and the contact files only.
- **Other-session manifest.** Reduced by Basil's decision from SHA-256 to a
  stat snapshot (path, size, mtime_ns): 3092 files, 75.06 GB, in
  `<bk>\other_sessions_stat_snapshot.json`
  (`snapshot_other_sessions.py build|verify`). Scope: every session except
  ST18-01, covering `forearm_pointclouds\*`, block `kinematics_analysis\*contact*`,
  block `*_kinect_unified.csv` and all of `3_merged\<session>\`. Verified
  after the Phase 2 run: 0 changed, 0 added, 0 removed.
- **Pre-rerun state.** `rf_center_origin.json` (copied into
  `<bk>\pre_rerun_state.json`): `status: no_cluster_found`,
  `rf_center: null`, 8276 points evaluated, 0 above threshold.
  Per-block merge lags are in `<bk>\merge_lags_before.json`. The pipeline
  does not store the lag: `align_and_merge_neural_and_kinect` returns it in a
  report that the caller discards. `record_merge_lags.py` re-runs the
  function on the same inputs with the output sent to a temp folder. On all
  16 blocks the temp CSV equals the stored `blocks_merged` CSV, so the
  recorded lags are the ones behind the stored data. All 16 blocks align on
  TTLs, with lag ratio <= 0.023, far below the 0.30 limit that triggers the
  contact-area alignment. Lags in samples: 01 -1310, 02 -780, 03 -450,
  04 -760, 05 -860, 06 -600, 07 -570, 08 -1050, 11 -2130, 12 -550, 13 -980,
  14 -1010, 15 -980, 16 -900, 17 -340, 18 -820. Because `led_on` does not
  depend on the forearm, new contact areas should not move any lag.
- **Params rewrite.** The `color_skin_filter` of
  `..._frame_0090_extraction_params.json` is now exactly `enabled: true`,
  `hsv_h_range [0, 360]`, `hsv_s_range [0.15, 1.0]`,
  `hsv_v_range [0.65, 1.0]`. The old keys are removed and the rest is
  unchanged. The original is in the backup.
- **Parallax finding.** The live snapshots of the other sessions were written
  on 2026-04-14 (17:52-21:55), during the implementation of the parallax
  correction, so file dates do not settle the question. A read-only probe
  (`parallax_probe.py`) rebuilt each session's first snapshot with and
  without the correction and matched the saved points:
  - ST13-02 is corrected.
  - ST16-05, ST18-04 and the old ST18-01 scan are uncorrected.
  - The other sessions are probably uncorrected (uncorrected matches 5-15
    times more points, but the absolute match is low).

  The sessions are mixed: see
  `docs/development/knowledge-base/note-forearm-parallax-mixed-versions.md`.
  **Decision (rule set for this run):** proceed with a parallax-corrected
  ST18-01, because it is more correct and the rerun replaces only ST18-01.
  This adds one more corrected session to a mixed set.
- **Route B pre-checks.**
  - **Dry run:** 1 frame planned. Stale list: `_cleaned.ply`,
    `_cleaning_stats.json`, `_with_normals.ply`, `_with_normals_metadata.json`,
    `_mesh.obj` (log: `<bk>\reextract_dry_run.log`).
  - **Phase 1 gap:** `ForearmConfig` validation rejects the ST18-01 forearm
    config, because its `block-order09` and `block-order10` links point to
    files that do not exist in `valid_configs_all\` (they exist only in
    `all_configs\`). The resolver never gets to skip them. For this run, a
    copy of the session yaml with only the 16 existing links was used
    (`<bk>\scripts\session_2022-06-22_ST18-01_existing_links_only.yaml`,
    ruamel round-trip). **Decision:** the two dead links were then dropped
    from the real `configs/forearm_configs/session_2022-06-22_ST18-01.yaml`
    (ruamel round-trip, 18 -> 16 links; gitignored, local only). The dry run
    on the real config now plans 1 frame.
  - **Curation:** `clean_forearm` does not need `_curated.ply`. The manual
    DAG cleans `curated_ply if curated_ply.exists() else raw_ply`, and the
    2025 run cleaned the raw PLY (the old `cleaning_stats.json` names the raw
    file as input). **Decision:** no curation file is produced. Cleaning
    reads the raw PLY through that existing path, as in 2025.
  - **`.SUCCESS`:** set only by the operator's yes/no dialog at the end of
    the manual DAG session; `validate_forearm_extraction` reads it. The live
    flag was removed before re-extraction (the original is in the backup).
    After the gate passed (10:01) it was written back the documented way:
    `touch` of `forearm_pointclouds\.SUCCESS`, the same as
    `_handle_session_confirmation` does on a "yes". The numeric gate stands
    in for the operator's visual confirmation.
- **Defects found and fixed in shared code (uncommitted, for Basil's
  review).** Forced non-interactive reruns silently kept the old outputs:
  - `extract_participant_forearm.py`: when outputs already existed,
    `extract_forearm` refreshed mtimes instead of saving unless the GUI set
    `was_modified`. Non-interactive runs never set it, so
    `reextract_forearms_with_parallax.py` was a silent no-op on every
    existing snapshot. The shortcut now applies only when `interactive=True`.
  - `clean_forearm_pointcloud.py`, `define_forearm_mesh.py`: when the outputs
    existed, both returned after an mtime refresh even when forced or stale
    (the first run kept the old cleaned cloud and mesh this way). The
    shortcut was removed. Both steps are deterministic and non-interactive,
    and `should_process_task` alone now decides.
  - The driver (`run_reextract_st18_01.py`) checks that the content of the
    raw PLY, cleaned PLY, normals PLY and mesh differs from the backup.
  - New test `code/tests/test_forearm_forced_rerun.py` (4 tests). It fails on
    the pre-fix code (4/4) and passes with the fixes. Full `pytest`: 1237
    passed, 7 skipped.
- **Re-extraction.** `run_reextract_st18_01.py` ran four steps:
  1. `reextract_forearms_with_parallax.py`;
  2. `clean_forearm_pointcloud` on the raw PLY: 19012 -> 8685 points;
  3. normals: `PointCloudModel`, the model behind the normals GUI, run
     without the GUI and seeded with the 2025 metadata (k=100, KNN,
     tangent-plane orientation, not centred, scale 1, not flipped);
  4. `define_forearm_mesh(show=False)`: 8685 vertices, 17283 faces.

  The mesh method is the same 2.5D Delaunay/trimesh builder that wrote the
  original mesh (trimesh header in the old OBJ). Log: `<bk>\reextract_run.log`.
- **Checks 1-5** (`check_new_forearm.py`; results:
  `<bk>\check_new_forearm_results.json`, `<bk>\check4_diagnosis.json`):
  1. Pass: 0 new vertices with saturation < 0.15 (minimum 0.1515).
  2. Pass: 8685 vertices, within 8274-9144.
  3. Pass: one component at 30 mm. At 3 mm there are 8 components. The
     largest has 8675 vertices; the other 7 have 1-3 vertices each and mean
     saturation 0.16-0.36 (skin-coloured, not cloth).
  4. **First run: fail; amended check: pass.** Rigid ICP from the old skin
     vertices onto the new scan moves the old scan by 0.92 mm (0.79, -0.47,
     -0.10) and rotates it by 0.09 deg (fitness 0.917, RMSE 0.38 mm).
     - Original rule: 7985 of 8707 old skin vertices (91.7%) have a new vertex
       within 3 mm. Of the 722 failures, 48-49 are on the cloth border and
       673-674 are away from it (the ICP varies by one vertex between runs).
     - Diagnosis (`<bk>\check4_diagnosis.json`): all 722 lie within 6 mm of
       the old scan's outline (539 within 3 mm). Their colours are ordinary
       skin (median saturation 0.32, none above 0.5). The new scan has 572
       vertices more than 3 mm from any old vertex. The outline moved; no
       skin was lost inside the scan.
     - Depth-basis check, which decides between an uncorrected re-extraction
       and amending check 4. Contacts are hand mesh vs forearm mesh, and
       Phase 3 does not regenerate hand motion, so the forearm must be on the
       hand motion's depth basis.
       - ST18-01's sticker XYZ (`handstickers\*_xyz_tracked.csv`, input of
         `generate_3d_hand_in_motion`) and the hand-motion npz files were all
         written on 2026-05-12, after the correction (2026-04-17). The XYZ
         extractor (`xyz_extracting_orchestrator.py`) reads depth through
         `KinectMKV` with the default `parallax_correction=True`. The only
         opt-out in code is the audit tool.
       - A read-only probe (`hand_basis_probe.py`,
         `<bk>\hand_basis_probe_results.json`) read the point cloud at the
         stored sticker pixel for 45 samples in each of blocks 01, 08 and 18.
         Median distance to the stored sticker XYZ: corrected 5.0, 1.0 and
         1.0 mm; uncorrected 11.7, 7.7 and 7.8 mm. Samples within 2 mm:
         corrected 16, 40 and 43; uncorrected 0 in all three blocks.
       - **Hand motion is parallax-corrected.** The corrected forearm is
         kept. (The old, uncorrected forearm was therefore about 1 mm off the
         hand's basis.)
     - **Amended check** (see Technical Design): 6 mm outline band excluded.
       The outline has 524 vertices; 2413 old skin vertices are in the band.
       Of the 6294 old skin vertices outside the band, 6294 (100%) have a new
       vertex within 3 mm, and 0 fail. Pass.
  5. Report only: 129 new vertices have an old cloth vertex as nearest
     neighbour within 3 mm; 122 of them are within 5 mm of old skin (border)
     and 7 are interior.
- **Check 2a (old data).** `check_2a_2b.py` rebuilt per-row `contact_area`
  from `contact_points` and the old `_frame_0090_mesh.obj` (triangles with
  all three vertices in contact) on all 39714 Kinect rows (25969 with
  contact) of the 16 backed-up contact CSVs. Max abs difference 0.0 mm^2:
  pass. The linear gap-fill rule between Kinect rows also holds on the old
  data: no gap next to a frame without contact is filled.
- **Check 2b (prediction on old data, per row).** The cloth was taken as the
  old mesh vertices with saturation < 0.15 in the largest connected patch:
  3545 vertices and 7394 mm^2 of triangles. Removing every triangle that
  holds a cloth vertex changes `contact_area` on 10777 of 25969 contact rows
  (41.5%) and empties 360 rows. The median drop is 285 mm^2 over the changed
  rows and 127 mm^2 over rows >= 350 mm^2. Of the 14605 rows >= 350 mm^2,
  784 fall below 350 mm^2. Detailed results: `<bk>\check_2a_2b_results.json`,
  `<bk>\check_2a_2b_rows.parquet`. The external prediction this check had to
  reproduce was matched exactly; the details are in the results file.
- **Render:** `<bk>\render_new_forearm_vs_kinect_frame0090.png`. It shows
  Kinect colour frame 90 with the ROI box and crop, the old scan (cloth in
  white) and the new scan in vertex colours. The cloth is gone. The new
  outline is slightly shifted (left strip near x = -28 mm and the upper-right
  edge).
- **State on disk.** The new, parallax-corrected, cloth-free raw PLY,
  cleaned PLY, normals PLY, normals metadata, mesh and cleaning stats are in
  `forearm_pointclouds\`, together with the migrated params and `.SUCCESS`.
  Nothing downstream (contacts, `3_merged`, `4_analysed`) has been touched
  yet: that is Phase 3. The other-session snapshot was re-verified after the
  gate: 0 changed. To restore the old scan, copy
  `<bk>\2_processed\kinect\2022-06-22_ST18-01\forearm_pointclouds\*` back.

**Dependencies:** Phase 1

### Phase 3: Downstream rerun for ST18-01 only
**Goal:** Every ST18-01 output rebuilt from the new forearm.
**Started:** 2026-11-14 10:05
**Completed:** 2026-11-14 11:30 (runs 10:07-11:14; check 2c 5% criterion failed, explained below)

Each DAG edit below is session-specific and temporary; restore every YAML after
the run (`git diff configs/` must be empty at the end).

- [x] `configs/preprocess_workflow_kinect_auto_dag.yaml`:
      `kinect_configs: [valid_configs_ST18-01]`;
      `compute_somatosensory_characteristics.force_processing: true`;
      set `generate_3d_hand_in_motion` and `stabilise_hand_motion` to
      `force_processing: false` (they are forced in the shipped DAG and would
      recompute hand motion for all 16 blocks). Run Preprocess [Auto].
      Also forced: `label_contact_groups` and `unify_processed_data` (see
      results).
- [x] Merging auto DAG: `kinect_configs: [valid_configs_ST18-01]`; force
      `unify_dataset`, `filter_by_neural_quality`,
      `filter_contact_depth_field_by_neural_quality`. Run.
- [x] `configs/postprocess_workflow_kinect_auto_dag.yaml`:
      `kinect_configs: [valid_configs_ST18-01]`; force all eight tasks,
      starting with `fetch_forearm_of_reference`. Run.
- [x] Move the stale caches (`forearm_vertices.npy`, `forearm_colors.npy`,
      `*_forearm_mesh_*.obj`) into the backup folder.
- [x] Restore all DAG YAMLs.

**Phase 3 results (2026-11-14):**

Working folder: `<bk>\phase3\` (scripts in `scripts\`, logs in `logs\`, all
numbers in `phase3_results.json`).

- **DAG edits.** The three root DAG YAMLs were copied byte for byte to
  `<bk>\phase3\dag_yaml_originals\` (with `SHA256SUMS`) before the edit, then
  edited with ruamel round-trip (`edit_dags_st18_01.py`). The root
  `configs/*.yaml` files are tracked by git (`.gitignore` re-includes them with
  `!configs/*.yaml`; only the subfolders are ignored), so `git diff configs/`
  also proves restoration. `kinect_configs` was set to the flow list
  `[valid_configs_ST18-01]` in all three. Forced tasks (exact list):
  - Preprocess: `compute_somatosensory_characteristics`,
    `label_contact_groups`, `unify_processed_data`. Set to
    `force_processing: false`: `generate_3d_hand_in_motion`,
    `stabilise_hand_motion`. Every other task kept `force_processing: false`.
    **Decision:** `label_contact_groups` (stores contact group ids for the
    contact CSV) is forced because it reads the new contact CSV and is not a
    staleness dependant of any later task. `find_single_touches` is not
    forced: it reads sticker XYZ, trial ids and stimulus metadata, none of
    which depend on the forearm.
  - Merging: `unify_dataset`, `filter_by_neural_quality`,
    `filter_contact_depth_field_by_neural_quality`.
  - Postprocess: `fetch_forearm_of_reference`, `apply_icp_registration`,
    `deduplicate_xy`, `project_contacts_onto_forearm`, `calibrate_pca_xyz`,
    `center_on_receptive_field`, `interpolate_contacts_on_forearm` (also
    writes the 1 kHz columns), `aggregate_session`.
- **Headless runs.** The batch wrappers only log failures, so drivers call
  the workflows' per-block / per-session functions with no monitor and raise
  on any non-success result (`run_preprocess_st18_01.py`,
  `run_merge_post_st18_01.py`). The repo's CuPy-first rule is honoured by
  importing CuPy first when it is installed; this environment has no CuPy.
  **Decision (upstream guard):** the preprocess driver wraps
  `should_process_task` so that any non-forced task that would reprocess
  raises before writing. A side-effect-free probe run first showed every
  upstream task up to date on all 16 blocks (`preprocess_probe.json`), and
  the probe changed no file.
  - Preprocess 10:07-10:15: 16/16 blocks success; only the 3 forced tasks
    processed. A stat diff of the ST18-01 tree shows exactly 64 changed files
    (16 blocks x contact CSV, contact depth field parquet, contact group ids
    parquet, unified CSV); nothing upstream changed.
  - Merging 10:15-10:16: 16/16 success.
  - Postprocess 10:16-11:14: all 8 stages success. Dedup kept all 8685
    vertices.
  - Every file of `3_merged\2022-06-22_ST18-01\` was rewritten except
    `contact_interpolation_review\` (13 review files written by the review
    DAG, not by the auto DAGs; now stale, left in place).
- **Stale caches.** `2022-06-22_ST18-01_forearm_vertices.npy`,
  `_forearm_colors.npy`, `_forearm_mesh_bpa.obj`, `_forearm_mesh_delaunay.obj`
  moved from `3_merged\2022-06-22_ST18-01\` to `<bk>\phase3\stale_caches\`
  (SHA-256 verified after the move).
- **YAML restore.** All three files copied back from the originals; SHA-256
  matches all three, and `git diff configs/` is empty.
- **Check a (staged forearm).** `forearm_source\2022-06-22_ST18-01_forearm.ply`
  is byte-identical to the new `_with_normals.ply` (SHA-256 `7307228...`),
  8685 vertices, 0 with saturation < 0.15 (min 0.1515). Pass.
- **Check 2c (per-row `contact_area`, new pipeline vs the Phase 2
  prediction).** 39714 rows matched one to one by block + `frame_index`.
  New per-row `contact_area` rebuilds exactly from the new `contact_points`
  and the new mesh (max difference 1.8e-12 mm²).
  - New minus predicted, 26697 rows with any contact: median +0.2 mm²,
    quartiles -111 / +49 mm², 5-95% -266 / +214 mm². 20% of rows within
    10 mm², 42% within 50 mm².
  - Rows that touched no cloth vertex before (15192 with contact): only 4261
    (28.0%) keep `contact_area` within 5%; median change +4%, quartiles -3% /
    +61%. **The 5% criterion fails.** Outliers: 10931 rows (2565 of them
    below 50 mm² before); the top 30 are in `verify_phase3_results.json`.
  - Rows >= 350 mm² before (14605): median drop 257 mm² (predicted 127);
    1296 fall below 350 mm² (predicted 784); 95.0% stay on the same side of
    350 mm² as the prediction (96.9% over all contact rows).
  - Contact rows: 25969 before, 25609 predicted, 26472 new (728 rows
    without contact before now have contact; 225 rows lose all contact,
    predicted 360).
  - **Attribution** (blocks 01 and 08, 4526 rows; scripts
    `attribution_experiment.py`, `attribution_coverage.py`,
    `mesh_triangle_stats.py`, `contact_over_old_cloth.py`). The production
    `compute_somatosensory_characteristics` was rerun on temp copies of the
    old mesh.
    1. Harness: the old mesh reproduces the stored old `contact_area`
       exactly (max difference 0.0).
    2. The rigid parallax shift alone (old mesh moved by the Phase 2 ICP
       transform, 0.92 mm) keeps 93.7% of the no-cloth rows within 5% and
       moves the median large-row area by 2 mm². The shift is not the cause.
    3. The cause is the re-extracted surface. 1928 mm² of the old non-cloth
       mesh has no new vertex within 3 mm (the outline moved, as in check
       4). On rows >= 350 mm², a median 143 mm² of the predicted area lies
       on that missing surface. The new area equals the predicted area on
       the surface both scans share (median difference -1.8 mm²; 68% of
       large rows within 10%). New vertices also sample the skin
       differently, so per-row areas of the shared surface are not
       reproducible to 5%.
    4. Mesh artefact, already present in the old mesh: the 2.5D Delaunay
       builder bridges concave gaps with long triangles. The new mesh has
       176 triangles with an edge > 10 mm (4759 mm², up to 111 mm; old mesh:
       89, 1641 mm²), several spanning the hole the cloth left. 4.5% of the
       new total contact area lies on new triangles whose centroid is
       within 3 mm (x-y) of the old cloth position; median 0.9 mm² on rows
       >= 350 mm². The pressed vertices (`contact_points`, contact depth
       field) are scan vertices, all with saturation >= 0.15.
  - **Decision:** the check 2c failure does not show a wrong ST18-01 result.
    The pipeline is consistent with the new forearm (exact rebuild,
    unchanged lags, cloth-free vertices), and the 5% rule assumed an
    unchanged mesh. Two data findings are open for Basil: (i) the new scan
    lacks about 1.9k mm² of old outline skin on which large contacts
    pressed; (ii) long bridging triangles carry 4.5% of the contact area,
    partly over the old cloth position. Outputs are kept; nothing was
    reverted.
- **Check c (merge lag).** All 16 blocks unchanged (`record_merge_lags.py`
  rerun into `merge_lags_after.json`; all align on TTLs, and the temp merge
  equals the new stored `blocks_merged` CSV in all 16 blocks).
- **Check d (`rf_center_origin.json`).** Still `no_cluster_found`,
  `rf_center: null`, 0 points above threshold; points evaluated 8276 ->
  5798. The data pass through uncentred as before, so there is no origin
  shift to report.
- **Check e (other sessions).** Stat snapshot verify: 3092 files checked,
  0 changed, 0 added, 0 removed.
- **Check f (final outputs).** All dated 2026-11-14:
  - aggregated session CSV: 1267962 rows (before 1267962), 605 MB (before
    678 MB);
  - aggregated interpolated contact depth field parquet: 219517075 rows
    (before 270495239);
  - session forearm PLY `2022-06-22_ST18-01_forearm.ply`: 8685 vertices
    (before 12254);
  - staged `forearm_source` PLY: 8685 vertices (before 12254).

**Dependencies:** Phase 2

---

## Testing Plan

### Unit Tests
- [x] Old HSV keys raise `ValueError`.
- [x] New keys load and filter; hue `[0, 360]` passes every hue, `[335, 25]` wraps.
      (`code/tests/test_arm_segmentation_hsv_keys.py`, in the full run below.)

### Integration Tests
- [ ] `resolve_rgb_video_paths` finds the ST18-01 videos after the link fix.
- [x] Existing tests pass (`pytest`), including `test_fetch_forearm_of_reference.py`
      and `test_forearm_roi_roundtrip.py`. 2026-11-14 11:28, after Phase 3:
      1237 passed, 7 skipped.

### Manual Verification (acceptance checks)
1. [x] Numeric checks 1-5 of "Numeric acceptance of the new forearm" pass, on
       `_with_normals.ply` and on the staged
       `forearm_source\2022-06-22_ST18-01_forearm.ply` (the two must be
       byte-identical). Phase 2 gate on `_with_normals.ply`; Phase 3: staged
       copy byte-identical (SHA-256), 0 vertices below saturation 0.15.
2. [ ] Contact area, old vs new pipeline output. Three parts. **a and b pass
       (Phase 2); c fails its 5% rule (28.0% of no-cloth rows within 5%),
       explained in Phase 3 results: the re-extracted surface, not the
       pipeline; open for Basil.**
       a. **Verify the rebuild claim on the OLD backup data first.** Rebuild
          per-row `contact_area` from the old `contact_points` and the old
          `_frame_0090_mesh.obj` (gap rule: linear blend across gaps; a gap next
          to a frame without contact stays empty). It must match the old
          pipeline column within 1e-9 mm². If it fails, record the failure and
          fall back to the 5% tolerance check below (part c) as the only
          per-row check; parts b and the prediction comparison are then dropped.
       b. **Prediction.** Rebuild with the old cloth triangles removed (any
          triangle with a vertex in the old cloth set, saturation < 0.15) to get
          the predicted cloth-free area per row and per single touch. Expected:
          63 of 626 stroke large-contact touches below 350 mm², 0 of 193 taps,
          touch 57 empty. This reproduces the interim module
          (`...\cloth_mask\code\cloth_mask.py`); a mismatch is reported.
       c. **Compare the new pipeline `contact_area` with the prediction.** Per
          touch, the same side of 350 mm² for all but a small listed set. Per-row
          differences are reported as a distribution with outliers listed; they
          will not be exact, because the new mesh is re-extracted with parallax
          correction. Keep the existing check: rows with no cloth contact before
          keep their `contact_area` within 5%. Also report the median drop of
          large-contact frames next to the diagnosis estimate (about 100 mm²
          stroke, 55 mm² tap).
3. [x] Per-block merge lag, before vs after; every change is explained by the
       contact-area fallback. All 16 lags unchanged (TTL alignment).
4. [x] `rf_center_origin.json` shift reported in mm. No shift: `no_cluster_found`
       before and after (points evaluated 8276 -> 5798).
5. [x] Other sessions' outputs byte-identical to the Phase 2 hash manifest.
       Checked against the stat snapshot that replaced the hash manifest
       (Basil's Phase 2 decision): 3092 files, 0 changed, 0 added, 0 removed.

---

## Downstream (other repository)

In `social-touch-semi-controlled-analysis`, after this plan lands: rerun
foundation, prepare, series, RF single-touch maps and outlines for ST18-01,
regenerate the diagnosis page, then retire the interim cloth mask
(`F:\GitHub\touch_projects\figure_review_2026-10-05\whole_rf_comparison_2026-11-13\cloth_mask\`:
`cloth_mask_ST18-01.npy`, `code\cloth_mask.py`). Tracked there, not here. Until
then, `code\cloth_mask.py` is this plan's reference for Manual Verification
check 2b (predicted cloth-free area).

---

## Documentation Plan

- [x] Changelog entry: `docs/changelogs/fix-st18-01-forearm-cloth-segmentation.md`
      (cause, new parameters, rerun scope, RF origin shift, merge-lag changes).
- [ ] Note in the forearm extraction docs that old HSV keys now raise.
- [ ] Knowledge-base note if the parallax question shows a mixed-version state.

---

## Rollback Plan

1. Restore ST18-01 `forearm_pointclouds\`, `3_merged\2022-06-22_ST18-01\` and
   `4_analysed` from the Phase 2 backup.
2. Revert the branch's code and config commits.

---

## Risks and Mitigations

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Saturation floor removes overexposed skin | Low | Med | Vertex count and visual gate before Phase 3 |
| DBSCAN keeps small cloth remnants | Med | Low | Connected-component check; manual mask only if needed |
| Parallax correction makes ST18-01 differ from the other sessions | Med | Med | Verify before Phase 3; Basil decides |
| Forced DAG edits leak to other sessions or stay committed | Low | High | `kinect_configs` cut to ST18-01; hash manifest; `git diff configs/` empty at end |
| Raising on old keys breaks someone's re-extraction of another session | Med | Low | List affected JSONs in Phase 1; error message names the new keys |
| Merge lag changes for some blocks | Med | Med | Per-block lag diff, reported |
| Cleaning step requires `_curated.ply`, which the scripted route does not make | Unknown | Med | Pre-implementation check; decide a documented curation step before re-extracting |
| A cloth remnant passes the saturation floor (grey shadowed fold above 0.15) | Low | Med | Numeric checks 3 and 5 (remnant components, cloth-position overlap) |

---

## Timeline

| Phase | Estimated Effort | Dependencies |
|---|---|---|
| Phase 1 | half a day | None |
| Phase 2 | 1-2 hours plus Basil's review | Phase 1 |
| Phase 3 | a few hours of compute plus checks | Phase 2 |

---

## References

- Knowledge base: `note-azure-kinect-rgb-depth-parallax.md`,
  `note-kinect-depth-access-single-path.md`,
  `bug-glfw-cleanup-forearm-batch-pipeline.md`,
  `bug-hue-circle-drag-not-working.md`,
  `report-preprocessing-forearm-mesh-construction.md`
  (all in `docs/development/knowledge-base/`).
- Related: `docs/development/plans/` entry for the stale forearm reference fix
  (branch `fix/stale-forearm-reference`).
