# Fix: white cloth in the ST18-01 forearm scan

**Date:** 2026-11-14
**Branch:** `fix/st18-01-forearm-cloth-segmentation` (stacked on `feature/contact-depth-fixed-direction`)
**Plan:** `docs/development/plans/active/fix-st18-01-forearm-cloth-segmentation.md`

## What was wrong

The forearm scan of session **2022-06-22_ST18-01** (Kinect colour frame 90 of
`block-order01`, the only live snapshot) contained a white cloth lying over the
subject's fingers. 3545 of its 12254 vertices (29%) had HSV saturation < 0.15
and formed one connected patch. The other sessions' scans have at most 1.3% such
vertices.

Cause, in this repo:

1. The frame 90 extraction parameters had
   `color_skin_filter {hsv_lower_bound [0,0,0.65], hsv_upper_bound [360,0.5,1.0]}`.
   Saturation 0 passed, so white passed. DBSCAN region growing kept the cloth
   because it touches the hand.
2. The current `ArmSegmentation` reads `hsv_h_range` / `hsv_s_range` /
   `hsv_v_range`. The old keys only raised a `DeprecationWarning` and were
   merged as dead keys, so a re-extraction would have silently used the
   default filter instead of the saved one.
3. Contacts on the cloth reached every downstream output: per-row
   `contact_area` and `contact_points` (all three vertices of a forearm
   triangle inside the hand mesh), the contact depth field, the merged and
   postprocessed blocks and the aggregated session.

## Code and config changes

- `ArmSegmentation.__init__` raises `ValueError` on `hsv_lower_bound` /
  `hsv_upper_bound`, naming the new keys. All 124 saved
  `*_extraction_params.json` files still use the old keys; each raises on
  re-extraction until migrated (none edited except ST18-01 frame 90).
- `code/scripts/_3_preprocessing/_3_forearm_extraction/config.yaml` and the
  `ForearmSegmentationParamsFileHandler` demo use the new keys.
- Forced non-interactive reruns of `extract_forearm`, `clean_forearm` and
  `build_mesh` silently kept the old outputs (mtime refresh instead of
  recomputation). Fixed; test `code/tests/test_forearm_forced_rerun.py`.
- Local config only (gitignored): `config_file_links` of the ST16-05, ST18-01
  and ST18-04 forearm session configs repointed to the current repo location;
  ST18-01's two links to configs that do not exist (`block-order09`,
  `block-order10`) removed.

## New ST18-01 parameters

Frame 90, saved ROI, `region_growing` unchanged (`dbscan_eps 30`,
`min_cluster_size 500`):

```json
"color_skin_filter": {
  "enabled": true,
  "hsv_h_range": [0, 360],
  "hsv_s_range": [0.15, 1.0],
  "hsv_v_range": [0.65, 1.0]
}
```

Skin saturation peaks near 0.3 and cloth near 0, so 0.15 sits in the empty
valley between them.

## Parallax basis

The old ST18-01 scan was extracted without the RGB-depth parallax correction.
The ST18-01 sticker XYZ and hand motion were generated after the correction
landed, through `KinectMKV` with `parallax_correction=True`. A probe at the
stored sticker pixels confirmed it: median 1.0-5.0 mm to the stored sticker
XYZ with the correction, 7.7-11.7 mm without. Contacts compare the hand mesh
with the forearm mesh, so the forearm was re-extracted **with** the correction,
on the hand's depth basis. The old scan was about 0.9 mm off that basis. The
sessions are now mixed (ST13-02 and ST18-01 corrected, most others not); see
`docs/development/knowledge-base/note-forearm-parallax-mixed-versions.md`.

## New forearm

8685 vertices, 0 with saturation < 0.15, one component at 30 mm. Every old skin
vertex more than 6 mm from the old outline has a new vertex within 3 mm. The
outline itself moved by a few millimetres, because the parallax correction moves
the ROI cut and the edge pixels.

## Rerun scope (ST18-01 only)

The three auto DAGs ran with `kinect_configs: [valid_configs_ST18-01]`. The
YAMLs were restored byte for byte afterwards (SHA-256 checked). Forced tasks:

- Preprocess: `compute_somatosensory_characteristics`, `label_contact_groups`,
  `unify_processed_data`. Hand motion was not regenerated
  (`generate_3d_hand_in_motion`, `stabilise_hand_motion` not forced). A guard
  made any non-forced task that would reprocess raise; none did. Exactly 64
  files changed: 16 blocks x contact CSV, contact depth field, contact group
  ids, unified CSV.
- Merging: `unify_dataset`, `filter_by_neural_quality`,
  `filter_contact_depth_field_by_neural_quality`.
- Postprocess: all eight tasks, from `fetch_forearm_of_reference` to
  `aggregate_session`.

`3_merged/2022-06-22_ST18-01/forearm_vertices.npy`, `forearm_colors.npy`,
`*_forearm_mesh_bpa.obj` and `*_forearm_mesh_delaunay.obj` are not written by
any DAG in this repo. They were stale and were moved out of the session folder.
`contact_interpolation_review/` (written by the review DAG) is now stale.

## Results

- Staged `forearm_source/2022-06-22_ST18-01_forearm.ply` is byte-identical to
  the new `_with_normals.ply`; the session forearm PLY has 8685 vertices
  (before 12254).
- Aggregated session CSV: 1267962 rows (unchanged). Aggregated interpolated
  contact depth field: 219517075 rows (before 270495239).
- Merge lags: unchanged on all 16 blocks. All blocks align on TTLs, which do
  not depend on the forearm.
- `rf_center_origin.json`: `no_cluster_found` before and after, so there is no
  origin shift.
- Other sessions: 3092 output files unchanged (size and mtime).
- Per-row `contact_area` against the prediction (old mesh minus the cloth
  triangles): median difference +0.2 mm², quartiles -111 / +49 mm². Rows
  >= 350 mm² lose a median 257 mm² (127 mm² predicted); 95% stay on the same
  side of 350 mm² as predicted.
- Phase 3 dataset accepted as the final ST18-01 output (Basil, 2026-11-14).
  The plan's check 2c (rows without cloth contact keep `contact_area` within
  5%) is waived.

## Known limitation of the ST18-01 outputs

Only 28.0% of rows that touched no cloth vertex before keep `contact_area`
within 5%. Causes:

- The re-extraction lost about 1.9k mm² of old non-cloth skin at the scan
  outline (no new vertex within 3 mm). Large contacts pressed there: a median
  143 mm² of the predicted area on rows >= 350 mm². The rigid 0.9 mm parallax
  shift alone keeps 94% of those rows within 5%, so it is not the cause. On
  the surface both scans share, new and predicted areas agree (median
  difference -1.8 mm²).
- The 2.5D Delaunay mesh bridges concave gaps with long triangles, including
  across the hole the cloth left: 176 triangles with an edge > 10 mm, 4759 mm².
  4.5% of the new total contact area lies on triangles over the old cloth
  position. The pressed vertices themselves are all skin-coloured
  (saturation >= 0.15).

## Abandoned attempt

A Phase 4 (mask the cloth on the original scan without remeshing) was started
and abandoned by Basil's decision. Its code was discarded and the Phase 3
forearm files were restored (SHA-256 verified; the staged forearm is
byte-identical to the `forearm_pointclouds` `_with_normals.ply`).
