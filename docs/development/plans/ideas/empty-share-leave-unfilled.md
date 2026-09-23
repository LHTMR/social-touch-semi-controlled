# Idea: Leave Empty-Share Gaps Unfilled

**Date:** 2026-09-23
**Status:** Idea

## Summary

On whole-hand blocks the morph pairs finger patches between two Kinect frames.
When several patches claim the same patch on the other side (fingers merging
or splitting), the shared patch is divided along a geodesic nearest-cluster
boundary (`surface_morph.nearest_share`). A claimant whose share comes out empty
currently gets Haonan's rule: the single geodesically-nearest vertex. That is a
documented exception to the fail-fast rule (Basil, 2026-09-23), counted per gap
as `empty_share_single_vertex` in the log and in each block's
`interpolation_report.json`.

The alternative is to leave such a gap unfilled, under a new gap reason
`empty_share`, so a finger never collapses to a single vertex for ~33 rows.
Decide after Basil's visual review of the whole-hand review videos.

## Rough Approach

- In `nearest_share`, signal the empty share (as now) instead of picking a
  vertex; let `interpolate_contact_column` catch it per gap and count the gap
  under `empty_share` in `GAP_REASONS`, with `is_interpolated = False`.
- Make the rule a required option (`empty_share: single_vertex | leave_unfilled`)
  in `configs/contact_interpolation_review_dag.yaml`, so both can be reviewed.
- Compare the two in the review videos of the whole-hand cells.

## Notes

- Frequency on ST13-01 (rf_centered, `contact_mode: auto` -> multi on the
  whole-hand blocks), gaps with at least one empty share out of the
  interpolable gaps:
  - block 02: 498 / 1743 (~29%)
  - block 04: 121 / 990 (~12%)
  - block 03: 1 / 2765
  - block 01 (one finger tip, single mode): not applicable.
- At ~29% in block 02, "leave unfilled" would drop a large share of the
  whole-hand interpolation, which is why the single-vertex rule was kept for now.
- Plan: `docs/development/plans/active/contact-interpolation-import.md`
  (Decisions, 2026-09-23).
