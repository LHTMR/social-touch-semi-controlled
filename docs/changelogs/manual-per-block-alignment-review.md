# Manual per-block alignment review

**Date:** 2026-12-08
**Plan:** `docs/development/plans/active/manual-per-block-alignment-review.md`

## What changed

A new last stage after postprocess step 7. A desktop review window sets, per neuron x block,
one constant shift (whole ms, default 0, no bound (`max_abs_shift_ms: null`; a bound can still be configured)) of every
camera-derived signal against the nerve signals (TTL, spikes, firing rate stay fixed). The new
postprocess task `apply_manual_alignment` writes the aligned blocks and session files.

- Window: `code/scripts/review_manual_alignment.py --dag-config configs/postprocess_workflow_kinect_auto_dag.yaml`
  (optional `--session ST16-05`, `--reviewer NAME`). Lanes on a shared nerve-time axis: LED state and
  edge markers over the TTL band, spikes and firing rate, contact depth (frames and 1 kHz), contact
  area, hand speed. Slider and field, previous/next touch and block, reason, Save / approve, Reset to 0.
  Live reading for the block's single touches: share of negative contact-to-first-spike delays and median,
  for the extrapolated onset (default) and the first-frame onset (upper bound), plus a suggested minimal
  shift (suggestion only).
- Decisions: `<session>/manual_alignment/<block>_manual_alignment.json`, status
  `pending_review` -> `review_completed`.
- Apply: `apply_manual_alignment` reads `blocks_contact_interpolated/`, writes
  `blocks_manually_aligned/` and `<session>_manually-aligned_semicontrolled_aggregated_session.csv` /
  `..._contact_depth_field_interpolated.parquet`. Existing step outputs are not touched. The stage refuses,
  writing nothing, while any block is not `review_completed` (shift 0 must be approved too) and lists the
  unreviewed blocks. A shift of 0 is a byte copy of the input.
- Config: task `apply_manual_alignment` in `configs/postprocess_workflow_kinect_auto_dag.yaml` (bound, step,
  column classification, review window options); documented in `configs/README.md`.

## Files

Added: `code/src/postprocessing/manual_alignment/` (`alignment_decision.py`, `column_classification.py`,
`shift_block.py`, `apply_stage.py`, `touch_delay.py`, `review_data.py`, `review_blocks.py`,
`gui/alignment_review_window.py`), `code/scripts/review_manual_alignment.py`,
`code/tests/test_manual_alignment.py`. Changed: `code/scripts/postprocess_workflow_kinect_auto.py`,
`configs/postprocess_workflow_kinect_auto_dag.yaml`, `configs/README.md`.

## Later changes

- Reading: the default delay is the projected contact start (edge-projected rows between the last no-contact
  frame and the first contact frame), falling back to the extrapolated onset; the first-frame onset stays as
  the upper bound. The suggested shift is based on it and is shown only.
- No maximum shift. The slider is symmetric-log (`slider_range_ms`, `slider_log_linear_ms`, `slider_positions`,
  tick labels under it): fine near 0, coarse at the ends, every integer ms in +/-10 reachable, 0 at the centre,
  position to value and back exact. It widens for a stored shift beyond its range; the numeric field takes any
  integer and stays the source of truth. Arrow keys stay with touch navigation.
- Window: 6-touch grid (`default_view: grid6`), Contact area / Hand speed / LED-TTL checkboxes (off by
  default), `[?]` tooltips, an Overview tab (neuron by block grid, double-click opens a block).
- Position indicators ("Page 2 / 9 - touches 7-12 of 50", "Touch 7 / 50", "Block 3 / 10"); previous / next
  are greyed out at the first and last page, touch or block.
- Responsiveness: blocks load in a background thread with a Loading state and controls disabled; the next and
  previous blocks are prefetched; the cache holds at most three blocks; block CSVs are read with the pyarrow
  engine and only the needed columns; a save updates one Overview cell from its decision file and the
  per-session "data updated" check is cached (`overview_ready_ttl_s`).
- `review.advance_after_approve: true`: after a successful Save / approve the window opens the next block (in order, wrapping, across loaded sessions) that is not `review_completed`; a refused save does not advance; when none is left it stays and shows "All loaded blocks reviewed".
- Single-touch bands: alternating green / red translucent bands (colours and alpha as in the single-touch review GUI, from `review.single_touch_band_*`, switch `show_single_touch_bands`) per approved single touch, labelled with the real `single_touch_id`; panel titles read "touch 119 (#101)" (id and time-order rank). Contact outside any touch has no band, so lone depth dots fall visibly outside a touch. Bands follow the camera shift.

## Not done

- The LED edge markers are frame-gap mid-points, not the fitted sub-frame edges.
- No robustness check (by design).
