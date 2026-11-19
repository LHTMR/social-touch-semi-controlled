# Camera frame placement on the nerve TTL: conventions and pitfalls

**Problem class:** putting 30 Hz camera frames on a 1 kHz nerve clock when the only link
between the two clocks is a blinking LED (camera) and a TTL line (nerve).

| Field | Value |
|---|---|
| Scope | merging stage, new DAG `merging_pipeline_frame_placement_dag.yaml` |
| Code | `code/src/merging/frame_placement.py`, `code/scripts/_4_merging/place_frames_on_nerve_ttl.py` |
| Output | `3_merged_frame_placement/<session>/` (sidecar, `blocks_merged/`, `blocks_filtered/`) |

## Conventions

- **The TTL is the fixed reference.** Only the camera frame times move. `T_k = a + k*P`
  is the nerve-clock time of the middle of the exposure of frame `k` (the Azure Kinect
  device timestamp is the mid-exposure point, `k4a.h`, SDK 1.4). `k` must be the contiguous
  0-based frame index; a gap raises.
- **Sub-frame edges.** A frame is a 33 ms integral, so a frame-held `led_on` flag knows an
  edge to one frame. The one partly lit frame at a transition has lit fraction `f`; with the
  corrected share `f_true = f**g` (see below), an on-edge is at `T_k + (0.5 - f_true)*E`,
  an off-edge at `T_k + (f_true - 0.5)*E`. Residuals drop from about 15 ms (frame-held) to
  about 1.4 ms (median SD). Both polarities are pooled in `a` and both residual means are
  reported per block.
- **P is shared; E and g are calibrated.** `P = 33.3446 ms` (338.3 ppm above nominal, 55
  blocks, inverse variance), `E = 28.4 ms` and `g = 1.595` are config values with provenance in the YAML and
  in every sidecar row. 1 ppm of error in `P` is 1 microsecond per second, so a 10 min
  block drifts 30 ms for 50 ppm; the residual-vs-time slope is reported and a slope beyond
  2 standard errors is a warning.

## Brightness is not lit time

The brightness of a partly lit frame, normalised between its local off and on levels, is
not the share of the exposure during which the LED was on. Read linearly with the nominal
frame length (`E` = 33.33 ms), it placed on-edges about 8 ms later than off-edges relative
to the TTL and gave a median residual SD of 4.7 ms. A calibration fitted from nerve TTL
pulse durations (281 pulses with both edges partly lit over 87 blocks: the TTL pulse
duration must equal the duration between the two LED edges) gives `f_true = f**g` with
`g` = 1.595 (95% CI 1.568 to 1.624) and `E` = 28.4 ms (27.6 to 29.2), one `g` for both
polarities. With it the on/off gap vanishes (median on and off residual means 0.0 ms) and
the median residual SD is 1.4 ms. `E` shorter than `P` means an edge can fall between two
exposures (no partly lit frame); such edges stay excluded. The smaller residuals resolve a
residual-vs-time slope of about +0.03 ms/s in most blocks, consistent with `P` (measured
with the uncorrected model) being about 30 ppm short.

## Why the frame period is not fitted per block

A per-block rate costs a second parameter against 4 to 31 edges per block; in the
prototype 44 of 99 blocks had fewer than 6 usable edges and the per-block fit failed 43
blocks. The prototype rates were compatible with one value (p = 0.93), so one fixed `P`
leaves a single parameter that 1 edge can solve.

## Normalisation pitfall

Min/max normalisation of the LED signal was dominated by 1 to 6 isolated corrupted white
frames per block (about 4x the on level) and wrongly marked 12 blocks (ST18-01, ST18-04)
as low contrast although the LED was clearly visible. Use block medians of the clean off
and on frames, list glitch frames (isolated, above `1 + glitch_factor`, both neighbours
below) in the sidecar, and exclude only the edges they touch. Also keep the ROI mean, not
the max over LED pixels: the max saturates and only 28% of edges have a partly lit frame,
against 67% with the ROI mean. The clip is lossy MPEG-4; edges whose transition smears over
two frames (class `double`) are excluded.

## Acceptance

Fail only on 0 usable edges or residual SD >= 8 ms; warn from 5 ms. With the uncorrected
lit fraction, the first draft (n >= 3, SD < 5 ms) would have failed about 36 of 99 blocks on
SD alone because the on-minus-off gap inflated the pooled SD (median 4.7 ms); with the
correction 97 of 99 blocks are under 5 ms. Changing a
threshold is a data decision, not an implementation one. All blocks are evaluated before
failures are reported.

## Output convention: row layout kept, frames outside the recording dropped

The new merge keeps the existing row layout: frame `k` on the nerve row nearest
`a + k*P`, camera columns on frame rows only, state flags forward-filled, contact and
location columns **not** interpolated. Reason: postprocess step 6 builds its own 1 kHz
rows from the frame anchor rows (non-null `frame_index`) and its gap rule needs frame
rows, so interpolating contact location upstream would hide the touch boundaries that
rule uses. Frames recorded after the nerve recording ends (or before it starts) have no
nerve row and are dropped, not padded.

## Downstream check (code reading; not run)

- **Postprocess step inputs.** `postprocess_workflow_kinect_auto.py` builds every block
  input as `<session_merged_output_dir>/blocks_filtered/<session>_semicontrolled_<block>_merged_data.csv`
  and its `_contact_depth_field.parquet`, and every output (`forearm_source`,
  `blocks_registered`, ..., `blocks_contact_interpolated`, the aggregated session files)
  below the same directory. Step 0 reads the forearm snapshots from the session's
  processed/primary directories, not from the merged directory. So the only switch is the
  per-session config value `session_merged_output_dir` (set to
  `3_merged_frame_placement/<session>`); no code and no DAG key changes, and nothing is
  written to `3_merged`.
- **Step 6** (`interpolate_contacts_on_forearm`) takes anchor rows from the non-null
  `frame_index` column (`anchor_rows_from_frame_index`) and times from `time_nerve`;
  `nerve_recorded_span` accepts NaN time only as a head or tail and a zero run only as a
  head. The new CSV has `frame_index` on frame rows only (reindexing leaves NaN
  elsewhere), consecutive frame indices (the gap rule needs a difference of exactly 1), and
  a dense, finite, increasing `time_nerve` over every row, so the whole block is the span.
- **Depth-field filter** selects rows of the sidecar with `np.isin(frame_index, surviving)`
  where `surviving` is the non-NaN `frame_index` of the filtered CSV; frames dropped as
  outside the nerve recording therefore leave the sidecar, and the check that every
  contacting CSV frame exists in the sidecar still holds.
- **Not verified by a run.** The postprocess chain on the new folder is deferred; the
  statements above come from reading the code, not from executing it.

## Related

- [Nerve conduction velocity adjustment](note-nerve-conduction-velocity-adjustment.md):
  the existing step truncates the lag with `int()`; the new merge rounds it.
