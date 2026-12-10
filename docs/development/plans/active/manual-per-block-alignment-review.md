# Plan: Manual per-block alignment review

**Date:** 2026-12-08
**Author:** Basil Duvernoy
**Status:** In Progress
**Base Branch:** `backup/frame-placement-phases`
**Branch:** `backup/frame-placement-phases` (not yet branched; no commit made)

---

## Overview

Last pipeline stage, after postprocess step 7: a desktop review window where the user sets, per neuron x
block, one constant shift of all camera-derived signals against the nerve signals, and an apply stage that
writes the aligned dataset. At high hand velocity sticker tracking and camera contact timing can lag the
nerve recording even though the LED/TTL placement is accurate to about 2 ms; in some neuron x block cases
(expected: neurons 2 = 16-05, 5 = 18-04, 8 = 13-03) single-touch delays stay negative (firing before contact).

## Decided design (fixed by the user)

1. One constant shift per neuron x block, in ms, default 0.
2. No maximum shift by default (`max_abs_shift_ms: null`); an optional bound stays configurable. The slider is symmetric-log over `slider_range_ms` (default +/- 200) and widens for a larger stored shift; the numeric field takes any integer.
3. The shift moves ALL camera-derived signals (LED, contact, depth, area, stickers, hand motion, frame index and
   camera times, the 1 kHz contact-interpolated features); nerve signals (TTL, spikes, IFF, firing rate) never move.
   On shifted blocks the LED no longer matches the TTL: that gap is the visible record of the decision.
4. Decision sidecar per block: automatic frame placement values, manual shift, reason (required if shift != 0),
   reviewer, timestamp, status. Reversible: 0 restores the original.
5. Spikes and firing rate stay visible. 6. No robustness check. 7. Desktop window (Qt), manual gate
   `to_be_defined -> pending_review -> review_completed`.
8. Gate (user decision): the apply stage refuses any block not `review_completed`; no option treats a missing
   or unreviewed decision as 0; the error lists every unreviewed block.
9. Live reading (user decision): negative-delay share and median for the extrapolated onset (default,
   emphasised) and the first-frame onset (upper bound, lags the contact by up to one frame); optional suggested
   minimal shift, never applied.

## Module contracts

| Module | Responsibility | Must NOT know about |
|---|---|---|
| `postprocessing/manual_alignment/alignment_decision.py` | decision model, bound/reason rules, JSON sidecar I/O, gate | columns, Qt, workflow |
| `.../column_classification.py` | camera vs nerve column rule from config; fails on unknown/ambiguous | files, shift |
| `.../shift_block.py` | row shift of camera columns and depth field, block file transform | decisions, workflow |
| `.../apply_stage.py` | gate + per-block transform + idempotency | aggregation, Qt |
| `.../touch_delay.py`, `review_data.py`, `review_blocks.py` | delay reading, block signals, block discovery | Qt |
| `.../gui/alignment_review_window.py` | window; writes decisions | the apply stage |
| `scripts/review_manual_alignment.py` | launcher | |
| `scripts/postprocess_workflow_kinect_auto.py` | flow: apply + re-aggregate | |
| `configs/postprocess_workflow_kinect_auto_dag.yaml` | every threshold, bound, column rule | |

## Phases

- [x] Phase 1: sidecar model and I/O, bound and reason rules, gate.
- [x] Phase 2: column classification (explicit lists + prefix/suffix, validation).
- [x] Phase 3: apply stage and DAG wiring (`apply_manual_alignment`, step 8), session re-aggregation.
- [x] Phase 4: review window and launcher.
- [x] Phase 5: config entries and `configs/README.md`.
- [x] Phase 6: tests (`code/tests/test_manual_alignment.py`), smoke test of the apply stage.
- [x] Phase 7: changelog and knowledge-base note.

## Decision log

- D1 Sidecar: JSON per block in `<session>/manual_alignment/<block>_manual_alignment.json`, written atomically.
- D2 Shift sign: positive = camera later on the nerve clock (row r takes row r - k). Delay (spike minus contact) falls by k.
- D3 Whole ms only: the shift is an integer; at 1 kHz it is whole rows, so no interpolation.
- D4 Reason required only at approval (`review_completed`) when shift != 0; drafts (`pending_review`) may omit it.
- D5 Apply: shift 0 is a byte copy of the input; vacated rows and rows beyond the end are missing; int/bool camera columns become float/object when shifted.
- D6 Depth field: each record's `row` moves with the camera, its `time_nerve` is re-read from the unchanged nerve clock; records leaving the block are dropped.
- D7 Output: `blocks_manually_aligned/` with the input file names; aggregated files `<session>_manually-aligned_semicontrolled_aggregated_*` (label in config) so the step 7 files are not overwritten.
- D8 Classification: nerve = `time, time_nerve, Nerve_spike, Nerve_freq, Nerve_TTL`; camera = explicit list + prefixes `contact_ sticker_ hand_` + suffix `_1khz`; unknown or double-matched column fails the stage even for shift 0. `time` and `time_nerve` are nerve clock columns (they do not move).
- D9 Gate has no relaxing option (user decision). Missing sidecar = `to_be_defined`.
- D10 Window draft: leaving an edited block saves `pending_review`; editing an approved block returns it to `pending_review` until re-approved. The window opens on the first unreviewed block.
- D11 LED edge markers: mid-gap time between consecutive frames of different LED state (good to half a frame), not the fitted sub-frame edge, because the fit needs the ROI clip and raw nerve CSV, which the review window does not read. The held LED line against the TTL band shows the gap.
- D12 Delay reading reuses the speed-dependence analysis definitions: first contact frame after no-contact (consecutive frames, run >= 2, trial and single touch id > 0, first onset per touch); extrapolated onset = first frame - depth/slope clipped to one frame period; quiet -300 to -100 ms, first spike -100 to +200 ms of the first contact frame; delays outside -120..150 ms dropped.
- D13 Suggested minimal shift = min(0, floor(q10 of trial means of extrapolated delay at shift 0)); shown only.
- D14 Toolkit: PyQt5 + matplotlib Qt5Agg (as the other GUIs in this repository); zoom/pan through the matplotlib toolbar.

- [x] Single-touch bands (alternating green / red, labelled with the touch id) in the grid and single views; config `review.show_single_touch_bands`.
