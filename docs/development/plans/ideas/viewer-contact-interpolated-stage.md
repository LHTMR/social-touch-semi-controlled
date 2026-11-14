# Idea: Show the Contact-Interpolated Stage in the Postprocessing Viewers

**Date:** 2026-09-23
**Status:** Idea

## Summary

Phase 5 of `contact-interpolation-import.md` adds the canonical stage
`interpolate_contacts_on_forearm` (folder `blocks_contact_interpolated/`), between
`center_on_receptive_field` and `aggregate_session`. The postprocessing viewers do
not list it yet (Decision Q): `postprocessing/gui/stage_depth_field.py`
(`STAGE_LABELS` and the per-stage accepted `coordinate_space` values) and
`code/scripts/postprocess_visualization.py` stop at `rf_centered`.

The new folder holds the same CSV and the same measured sidecar (byte copy) as
`blocks_rf_centered/`, plus the flag `contact_points_is_interpolated` and the
interpolated depth field `<block>_contact_depth_field_interpolated_pca-xyz.parquet`
(schema `contact_depth_field_interpolated` v2, readable with
`interpolated_depth_field_io.read_block_depth_field`). A viewer could step through
the 1 kHz rows and show measured and interpolated contacts (and their depth) as
different markers.

## Rough Approach

- Add the stage to `STAGE_LABELS` with its folder and the accepted spaces
  (`rf_centered`, or `pca_calibrated` for the RF-centring passthrough sessions).
- Teach the depth-field view to read the v2 table (`row` instead of
  `frame_index`, `is_measured`), keyed by CSV row rather than Kinect frame.
- Decide how a scrubbing viewer samples 1 kHz rows (every row, or anchors plus
  a slider inside a gap).

## Notes

- The shared reader `contact_depth_field_io.read_contact_depth_field` cannot read
  the v2 table (it requires a non-null int32 `frame_index`).
- Until then, the measured data of the new folder can be viewed as `rf_centered`
  (same CSV columns, same sidecar).
