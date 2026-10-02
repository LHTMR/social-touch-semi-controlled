# Fix: stale reference forearm in postprocessing

**Date:** 2026-10-02
**Branch:** `fix/stale-forearm-reference`

## What was wrong

`fetch_forearm_of_reference._find_forearm_ply` used `{session}_unified_registered.ply`
when it existed and otherwise fell back to `sorted(forearm_pointclouds/*.ply)[0]`,
which is any PLY in the directory. For the single-snapshot session
**2022-06-22_ST18-01** that fallback picked
`..._block-order01_kinect_frame_0011.ply` (2 737 points, from 2025-09-05). That is
a snapshot from an earlier annotation. The current forearm ROI metadata
(2025-12-01) lists only **frame 90**.

Preprocessing had computed every ST18-01 contact against frame 90. The
`ForearmCatalog` loads the snapshot that the metadata lists. All sampled
depth-field vertices lie exactly on frame-90 vertices (0.00 mm nearest-neighbour
distance) and have a median distance of 27 mm to frame 11. Postprocessing then
projected those contacts onto the frame-11 surface: mean displacement 26 mm,
max 102 mm. The deduplicated forearm (1 094 vertices), the PCA frame, the
RF-centring input and the contact interpolation were all built on the wrong
arm.

## The rule now enforced

The forearm ROI metadata `{session}_arm_roi_metadata.json` is the source of
truth:

* **one snapshot:** the reference is `{output_stem}_with_normals.ply` for that
  entry. Registration and `ForearmCatalog` use the same file. No unified PLY or
  transforms JSON may exist next to it.
* **two or more snapshots:** the reference is `{session}_unified_registered.ply`.
  The keys of `{session}_registration_transforms.json` must equal the metadata's
  `"<video_stem>:<representative_frame_id>"` set.
* In both cases the reference must not be older than the metadata.
* The staging step compares content instead of mtime. A staged
  `forearm_source/{session}_forearm.ply` that is not byte-identical to the
  reference raises unless `force_processing` is set. The copy now gets a fresh
  mtime, so the stages downstream see it as a new input.

Every violation raises with the session, the directory, the PLY candidates and
the metadata. The `*.ply` fallback is removed.

## Audit (all 11 sessions in `postprocess_workflow_kinect_auto_dag.yaml`)

| Session | Branch taken | Staged PLY matches current rule |
|---|---|---|
| ST13-01, ST13-02, ST13-03, ST14-01, ST14-02, ST14-04, ST16-02, ST16-03, ST16-05, ST18-04 | unified (transform keys = metadata, newer than metadata) | yes |
| **ST18-01** | `*.ply` fallback, which picked `frame_0011.ply` | **no**: frame 90 `_with_normals.ply` is required |

Only ST18-01 was affected.

## Rerun of ST18-01

The canonical workflow ran on ST18-01 alone with `force_processing: true` on all
eight tasks. It used a scratch copy of the DAG YAML; the repository YAML was not
edited. Run: 2026-10-02 13:31 to 14:39 (4 063 s), exit 0, every stage SUCCESS.
The replaced outputs are backed up in
`3_merged/2022-06-22_ST18-01_backup_stale_forearm_20261002/`.

| | Before | After |
|---|---|---|
| `forearm_source` | frame_0011.ply, 2 737 pts | frame_0090_with_normals.ply, 12 254 pts (md5 d7834775…, identical to source) |
| dedup (ε 0.5) | 2 737 → 1 094 | 12 254 → 12 254 |
| ICP | passthrough (single snapshot, no transforms) | passthrough |
| projection displacement | mean 26.0 mm, max 102 mm | 0.00 mm (contacts already on this surface) |
| RF centre | no_cluster_found (927 pts) | no_cluster_found (8 276 pts) |
| interpolation `forearm_vertex_count` | 1 094 | 12 254 |
| gaps interpolated / rows filled | 17 116 / 553 406 | 17 116 / 553 406 |
| depth field: measured / filled rows | 18.67 M / 105.1 M | 18.67 M / 251.8 M |
| aggregate CSV rows / anchor contact rows | 1 267 962 / 25 045 | 1 267 962 / 25 045 |
| aggregate parquet rows | 123.8 M | 270.5 M |

The gap counts do not change because they depend on anchors and touch labels,
not on the surface. The number of filled depth-field rows grows because the
geodesic paths now cross a 12 254-vertex surface instead of a 1 094-vertex one.

## Not regenerated

These artifacts in `3_merged/2022-06-22_ST18-01/` are not written by the
canonical workflow and were still built on frame 11:

* `contact_interpolation_review/`
* `2022-06-22_ST18-01_forearm_{vertices,colors}.npy`
* `2022-06-22_ST18-01_forearm_mesh_bpa.obj`

Re-run the contact-interpolation review workflow for ST18-01 if they are needed.

The viewers `postprocess_visualization._load_unified_forearm` and
`postprocessing/gui/forearm_stage_inspector.py` still contain the same
`*.ply` fallback (display only).
