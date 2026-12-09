# Manual per-block alignment review: conventions and pitfalls

| Field | Value |
|---|---|
| Scope | last postprocess stage, task `apply_manual_alignment` |
| Code | `code/src/postprocessing/manual_alignment/`, `code/scripts/review_manual_alignment.py` |
| Output | `<session>/manual_alignment/*.json`, `blocks_manually_aligned/`, `*_manually-aligned_semicontrolled_aggregated_*` |

## Conventions

- **Sign.** Positive shift = camera signals later on the nerve clock; row `r` takes the value of row `r - k`.
  A shift of `k` ms lowers every contact-to-first-spike delay by `k` ms. Negative single-touch delays
  (firing before contact) therefore need a negative shift (camera earlier).
- **What moves.** Everything from the Kinect (LED, contact, depth, area, stickers, hand motion, frame index,
  `time_kinect`, trial and touch ids, 1 kHz contact features). Not `time`, `time_nerve`, `Nerve_spike`,
  `Nerve_freq`, `Nerve_TTL`. Classification is by config lists and prefix/suffix rules; an unclassified column
  fails the stage, so a column added by a new upstream step must be listed (or fall under a prefix) first.
- **LED/TTL gap.** After a non-zero shift the LED edges no longer sit on the TTL edges by exactly the shift;
  this is the record of the manual decision, not an error.
- **Gate.** No block is applied without `review_completed`, shift 0 included. There is no relaxing option.
- **Depth field.** Its `row` follows the camera; its `time_nerve` is re-read from the CSV nerve clock.
- **Onsets.** The first contact frame lags the true contact by up to one frame (first-frame depth / indentation
  speed is about 27 to 30 ms at every speed), so a first-frame delay reads too negative and would push the
  reviewer to over-shift. The window shows the extrapolated onset first.

## Pitfalls

- Shifted `int` and `bool` camera columns become float/object with missing values (CSV: `1.0`, empty).
- The up-to-date check compares file times: after editing a decision the newer sidecar triggers a rewrite.
- Run the window and tests in the `social-touch` conda environment with `PYTHONPATH=code/src;code/scripts`
  (plain `python.exe` crashes with 0xc06d007f).


## Update: no bound, log slider, responsiveness

- `max_abs_shift_ms` is optional (`null` = any integer shift; the apply stage handles shifts larger than the
  block by vacating all camera rows and dropping all depth-field records). The slider is symmetric-log
  (`slider_range_ms`, `slider_log_linear_ms`, `slider_positions`): shift = sign(p) * round(L * (exp(|p|/N * ln(1+R/L)) - 1)),
  exact inverse for typed or loaded values; it needs N large enough that the slope stays under 1 ms per position.
- The window never reads block files on the GUI thread (background loader, 3-block cache, prefetch). Saving a
  decision writes the JSON atomically and updates one Overview cell; the full Overview scan runs only when the
  tab is shown, and its per-session readiness check is cached for `overview_ready_ttl_s`.

- Depth dots (`contact_depth`, frame rate) can lie outside any kept touch (`single_touch_id` 0); the 1 kHz depth line is filled only within a touch (`touch_scope: within_touch`), so such frames show as isolated dots. The alternating bands (frame-row `single_touch_id` runs) mark which frames belong to a touch.
