# Phase 0 findings: contact features at 1 kHz

**Plan:** `docs/development/plans/active/contact-features-1khz.md`, Phase 0
**Date:** 2026-10-02
**Script:** `scratch/phase0_spike.py` (plain numpy/scipy; read-only on pipeline data)
**Environment:** conda env `social-touch` (`D:/Programming/anaconda3/envs/social-touch/python.exe`;
there is no env named `social-touch-env` on this machine), scipy 1.15.2, pandas 2.3.3
**Raw numbers:** `phase0_metrics.json` (all candidate factors, all quantiles)

## Verdict

**GATE FAILED on G1** in both sessions. G2 passes. Per the resolved decisions
(D2 not chosen), work stops here and goes back to Basil. No contingency was
selected.

| Session | Snapshots | G1 median `area_1khz / contact_area` (gate [0.5, 2.0]) | G2 median gap dip (gate ≥ 0.5) | Gate |
|---|---|---|---|---|
| 2022-06-22_ST18-01 | single | **0.387** (IQR 0.143–0.946, n = 24 989) | 0.821 (IQR 0.480–0.964, n = 16 762) | **FAIL** (G1) |
| 2022-06-14_ST13-01 | multi (4) | **0.388** (IQR 0.325–0.456, n = 6 727) | 0.657 (IQR 0.429–0.844, n = 5 023) | **FAIL** (G1) |

The values are at `max_edge_factor = 3.0`. G1 is insensitive to the factor:
over factors 2.0 to ∞ the median moves only from 0.384 to 0.418 (ST18-01) and
from 0.378 to 0.390 (ST13-01). The failure therefore does not come from the
long-edge filter.

## Sessions used

The snapshot count comes from `2_processed/kinect/<session>/forearm_pointclouds/*_registration_transforms.json`.

- **ST18-01, single snapshot.** It has no `_registration_transforms.json`. It
  is the only valid session without one; the other 10 valid sessions have 3–8
  transforms. 16 blocks, 17 116 filled gaps.
- **ST13-01, multi snapshot.** It has 4 transforms, `mode: average`. 4 blocks,
  5 026 filled gaps. I chose it over ST16-05 (8 snapshots) because its parquets
  are about 0.2 GB against about 3.3 GB.

## Triangulation-frame checks (deviation D1)

| | ST18-01 | ST13-01 |
|---|---|---|
| N (dedup = RF-centred = `n_vertices_deduped`) | 1 094 | 1 807 |
| Kabsch residual, dedup → RF-centred (tolerance 0.2 mm) | 0.082 mm | 0.083 mm |
| Min XY separation, dedup frame (ε = 0.5) | 1.000 mm | 0.506 mm |
| Min XY separation, **RF-centred** frame | 0.141 mm | **0.000 mm** |
| RF-frame vertex pairs closer than ε in XY | 262 | 1 130 |
| Triangles whose RF-XY orientation disagrees with the majority | 13 | **956 of 3 586** |
| Raw Delaunay triangles; coplanar points | 2 118; 0 | 3 586; 0 |
| Median unique-edge XY length | 1.000 mm | 1.053 mm |

D1 is confirmed. The RF-centred XY is not single-valued: ST13-01 has
coincident XY points and 27 % folded triangles. A triangulation in that frame
would be wrong. In the dedup frame every check passes. The vertex order also
corresponds: the Kabsch residual is below 0.1 mm with the identity index map.

## `max_edge_factor`: proposed value 3.0

- **Histograms** (`phase0_edges_<session>.png`). ST18-01 lies on an exact 1 mm
  grid, so its edges are 1 and √2 times the median. ST13-01 has a dense mode up
  to about 2× the median, then a sparse tail out to 30×. At 3.0 the ST13-01
  histogram is in the trough between that mode and the hull tail.
- **Dropped triangles** (`phase0_dropped_<session>.png`). At 3.0, 51 of 2 118
  (ST18-01) and 89 of 3 586 (ST13-01) triangles are dropped. All of them are
  hull slivers or bridge concavities. ST18-01 has two large concave bays, about
  10 × 30 mm on the right side and 5 × 25 mm on the left. No interior triangle
  is dropped.
- **Sensitivity.** The dropped counts are, for factors 2 / 2.5 / 3 / 4:
  75 / 53 / 51 / 38 (ST18-01) and 177 / 112 / 89 / 57 (ST13-01). The gate
  metrics hardly move between 2.5 and 4.

## G1 detail: why the anchor ratio is about 0.39

Diagnostics on anchors with `contact_area > 0`. `hull_xy` is the dedup-frame
convex-hull area of the anchor's distinct snapped vertices.

| | ST18-01 | ST13-01 |
|---|---|---|
| median `area_1khz / hull_xy` | 0.753 | **0.508** |
| median `contact_area / hull_xy` | 1.54 | 1.49 |
| median `contact_area` per distinct snapped vertex (grid cell ≈ 1.0–1.1 mm²) | 2.91 mm² | 2.01 mm² |
| ratio, patches of 3–20 distinct vertices | 0.00 | 0.29 |
| ratio, 20–50 | 0.86 | 0.37 |
| ratio, **50–100** | **0.974** (IQR 0.917–1.029) | 0.367 |
| ratio, 100–200 | 0.894 | 0.398 |
| ratio, 200–400 | 0.297 | 0.401 |
| ratio, ≥ 400 | 0.356 | 0.394 |

The two sessions reach the same median by two different mechanisms.

1. **ST13-01 (multi snapshot): this is risk R1, confirmed.** The ratio is
   about 0.37–0.40 at every patch size. The 30 Hz area per distinct snapped
   vertex is 2.0 mm², about twice the grid cell. So snapping puts the contact
   on roughly half the vertices under the patch, and `area_1khz` fills only
   51 % of the snapped set's own hull. A set with that many holes fails the
   3-vertex rule on most triangles. Coverage still looks high (median 0.88),
   because a vertex counts as covered if any one of its triangles is complete.
   High coverage therefore does not rule out sparsity.
2. **ST18-01 (single snapshot): the definitions agree where the contact lies
   on the cloud.** For mid-size patches (50–200 vertices) the ratio is about
   0.9–0.97. The median falls because of the two extremes:
   - Small patches (< 20 vertices, 3 919 anchors) give area 0: too few snapped
     vertices form a complete triangle.
   - Large patches (≥ 200 vertices, 8 947 anchors) have a ratio of about 0.3.
     The ST18-01 reference cloud is only about 23 × 60 mm, 1 624 mm² of kept
     area, so whole-hand contacts reach past it and snap onto its edge. The
     95th percentile of `contact_area` per distinct vertex is 147 mm².

**Surprising, and upstream of this plan: ST18-01's reference forearm looks
stale.** `forearm_source/2022-06-22_ST18-01_forearm.ply` is byte-identical to
`forearm_pointclouds/..._kinect_frame_0011.ply`, dated 2025-09-05.
- The current `arm_roi_metadata.json`, dated 2025-12-01, lists only frame 90.
- `..._frame_0090_with_normals.ply` is about 4.5× larger.
- `fetch_forearm_of_reference._find_forearm_ply` falls back to "any `.ply`" in
  sorted order when no unified PLY exists. It picked frame 0011.
- That fallback contradicts the repo's fail-fast rule. It probably explains
  ST18-01's small cloud and its large-patch deficit.

None of this was changed here.

## G2, coverage and other numbers (factor 3.0)

| | ST18-01 | ST13-01 |
|---|---|---|
| Gap dip: median (p05–p95) | 0.821 (0.155–1.078) | 0.657 (0.179–1.004) |
| Gaps excluded, both anchors' `area_1khz` = 0 | 354 | 3 |
| Anchor coverage: median (IQR) | 0.973 (0.918–0.994) | 0.882 (0.840–0.912) |
| Anchor coverage: mean | 0.823 | 0.857 |
| Rows with area 0: anchors / filled rows | 13.5 % / 2.6 % | 1.2 % / 0.3 % |
| Distinct vertices per row, median: anchor / filled | 99 / 100 | 111 / 106 |

The dip definition is the min of `area_1khz` over the filled rows of a gap,
divided by the mean `area_1khz` of its two bracketing anchors. Every filled run
was checked to be bracketed directly by anchor rows that have sets; otherwise
the script raises.

Figures: `phase0_ratio.png`, `phase0_dip.png`, `phase0_coverage.png`.

## Plan premise found false: anchor depth is not bitwise equal

The success criterion "`contact_depth_1khz == contact_depth` bitwise" does not
hold.
- Only 22 333 of 24 989 (ST18-01) and 6 300 of 6 727 (ST13-01) anchors are
  bitwise equal.
- The maximum differences are 7.1e-15 mm absolute and 4.5e-16 relative, so at
  most 1–2 ulp.
- The CSV `contact_depth` and the parquet `signed_depth_mm` are the same value
  serialised differently, for example `3.626518249511719` against
  `3.6265182495117188`.
- The criterion should become `|Δ| ≤ 1e-12 mm`, or `np.isclose` with a
  rel 1e-15 bound.

## Options for Basil (none chosen)

The D2 options are unchanged: (i) close the set on the triangulation,
(ii) count triangles with ≥ 2 vertices in the set, (iii) accept the bias and
document it per session.

Two observations bear on the choice:
- G1 compares against a 30 Hz area measured on a different mesh, and
  ST18-01's mid-size patches show that the two definitions agree where the
  geometry allows.
- The ST18-01 large-patch deficit is a reference-cloud problem that no D2
  option fixes.
