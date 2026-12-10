# Idea: Harden Depth-Field Interpolation

**Date:** 2026-09-23
**Status:** Hardening done (plan `contact-interpolation-import.md`, Phase 3b, 2026-09-23). One known discrepancy remains, documented below.

## Summary

`code/src/postprocessing/contact_interpolation/interpolate_depth_field.py`
(Haonan) morphs the per-vertex contact depth field across the Kinect→neural
merge gaps. It came in with the contact-interpolation import for history only,
and broke the fail-fast rule in several places. Basil decided on 2026-09-23 to
harden it as a standalone tool, to the standard of `interpolate_contact_points.py`.
The review video does not use it: depth for the video is carried through the
contact morph in a later step.

## What was done (Phase 3b)

- **Aggregation.** `--aggregate mean` is a true per-vertex sum / count. `min`
  (deepest, the default) and `max` are kept. All three sort each vertex's values
  before reducing them, so the result does not depend on row or path order, bit
  for bit. The same rule applies to duplicate `(frame, vertex)` input rows and
  to several morph paths landing on one vertex. `min` of signed depth equals the
  `np.maximum.at` on penetration in `stage_depth_field.py`.
- **Input contract.** Reading raises if `units` is missing or not `mm`, if
  `sign_convention` is missing or not `negative_is_penetrating`, if the schema
  version does not carry `vertex_id`, or if a column is missing or has another
  dtype. The PLY vertex count check is mandatory (`check_reference_vertex_count`),
  every `vertex_id` must be in range, and every stored point must lie ≤ 15 mm
  from the vertex its id names.
- **Silent skips became raises:** missing time column, a frame spanning several
  CSV rows, a contacting frame with no CSV row, a block without its merged CSV
  (the CLI pairs `--fields` and `--merged` by order and checks the block tags),
  an empty morph, a non-finite time on an output row.
- **Shared rules.** The anchor and gap rule (consecutive `frame_index`; reasons
  `onset`/`offset`/`frame_skip`/`no_contact`), the `empty_share_single_vertex`
  counter, the ≤ 15 mm on-surface check and the reference-forearm checks moved to
  `contact_interpolation/interpolation_rules.py`, used by both tools.
- **Structure.** Pure `interpolate_depth_table` plus a thin CLI with required
  paths. Output parquet: schema `contact_depth_field_interpolated` v1,
  `signed_depth_mm` float64, `x/y/z` float32, `vertex_id` int32, `is_measured`
  (True on anchor rows, False on interpolated rows), atomic write; the reader
  raises on an unknown schema or version. The input metadata is carried forward,
  with the parameters, gap counts and source commit `e4c2649` added. The writer
  of `contact_depth_field_io.py` is not reused: its package root imports Open3D,
  OpenCV and PyQt5, and its schema is per-frame, not per-row.

## Known discrepancy (not fixed)

The depth tool clusters the **unique vertex ids** of a frame, after aggregation.
The contact tool clusters the **raw CSV points**, including duplicates and
≤ 0.1 mm offsets. Patch clustering, the minimum patch size and the matching
therefore see slightly different point sets.

- Whole-hand blocks: the two tools land on different vertex sets in ~3% of the
  interpolated rows. ST13-01 block 02: 1670 of 56 361 rows (2.96%), median
  Jaccard 0.944 on the rows that differ. The empty-share count also differs
  (482 gaps here vs 498 in the contact tool).
- Single-finger blocks agree exactly: ST13-01 block 01, 28 515 of 28 515 rows.

Possible fix if the two must agree: morph the depth field on the same raw point
set as the contact tool (carry each raw point's depth), or cluster the contact
tool on unique vertices too. Neither is needed while the depth tool stays
standalone.

## Notes

- The known limitation is also stated in the module docstring.
- Source: plan `contact-interpolation-import.md` (task 2.7; Phase 3b; Decision F).
