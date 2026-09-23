# Idea: Harden Depth-Field Interpolation

**Date:** 2026-09-23
**Status:** Idea

## Summary

`code/src/postprocessing/contact_interpolation/interpolate_depth_field.py`
(Haonan) morphs the per-vertex contact depth field across the Kinect→neural
merge gaps. It came in with the contact-interpolation import for history only:
nothing calls it, and it breaks the fail-fast rule in several places. It has to
be hardened before any workflow uses it.

## Rough Approach

- Replace `--aggregate mean` with a true mean. At present, when several paths
  land on one vertex the depths are folded pairwise (`0.5 * (previous + depth)`),
  so the result depends on path order and is not the mean.
- `load_depth_field`: raise when the `units` metadata key is missing instead of
  defaulting it to `"mm"`.
- Make the PLY vs `reference_ply_vertex_count` check mandatory. Reuse
  `check_reference_vertex_count` from `interpolate_contact_points.py`, or
  `validate_vertex_ids_against_reference` in `contact_depth_field_io.py`, which
  also checks the id range.
- Replace the silent skips with raises: a parquet with no matching merged CSV, a
  contacting frame with no merged-CSV row, a missing time column (NaN times),
  an empty morph.
- Use the frame-index anchor rule and gap-reason counts from
  `interpolate_contact_points.py`, and add an `is_interpolated` flag and
  on-surface checks to match it.
- Split the pure logic from the CLI, as was done for the contact tool.

## Notes

- The known defects are also listed in the module docstring.
- Source: plan `contact-interpolation-import.md` (Out of Scope, task 2.7).
