# Forearm point clouds: parallax-corrected and uncorrected versions coexist

## 1. Symptom

The saved forearm point clouds in `2_processed/kinect/<session>/forearm_pointclouds/`
do not all come from the same version of the Kinect data-access layer. Some
were extracted before the RGB-depth parallax correction
(`note-azure-kinect-rgb-depth-parallax.md`, commit `e3bab51`, 2026-04-17),
one at least after it. Nothing in the saved files records which: the
extraction parameters JSON, the PLY header and the ROI metadata carry no
`PARALLAX_CORRECTION_VERSION` field.

File dates do not settle it. Most live snapshots were written on 2026-04-14
between 17:52 and 21:55, while the correction was being implemented in the
working tree (its plan's Phases 1-2 are dated 2026-04-14, the commit
2026-04-17). The re-extraction plan
`plans/pending/apply-parallax-correction-to-saved-forearms.md` was never run.

## 2. Investigation (2026-11-14)

A read-only probe rebuilt, for the first snapshot of every session, the full
unsegmented Kinect cloud twice through `KinectMKV(..., parallax_correction=True)`
and `=False` (the same `FrameDepthAverager` mean for averaged snapshots), then
counted the saved raw-PLY points that match a rebuilt point (XYZ within
1e-3 mm, RGB within 1/255).

| Session | Saved points | Match corrected | Match uncorrected |
|---|---|---|---|
| ST13-02 | 22828 | 22741 | 450 |
| ST16-05 | 35263 | 994 | 34472 |
| ST18-04 | 33574 | 797 | 31108 |
| ST18-01 (frame 0090, 2025-12-01) | 27629 | 6584 | 23251 |
| ST18-02 | 31002 | 2924 | 23276 |
| ST13-01, ST13-03, ST14-01..04, ST15-01/02, ST16-02..04 | 8747-32391 | 9-486 | 570-6259 |

Reading:

- ST13-02 matches the corrected pairing (99.6%).
- ST16-05 and ST18-04 match the uncorrected pairing (98% and 93%).
- The remaining sessions match neither pairing well. The uncorrected pairing
  matches 5-15 times more points than the corrected one, so they are most
  likely uncorrected. The low absolute match is unexplained (a different
  frame set or code version at extraction time is possible). Verdict:
  probably uncorrected, not proven.
- Only the first snapshot of each session was probed. Sessions with several
  snapshots use `<session>_unified_registered.ply` built from all of them, and
  the other snapshots were not tested.

Probe script and per-session counts: `parallax_probe.py` and
`parallax_probe_results.json` in
`02_data/semi-controlled/_backup_2026-11-14_st18-01_cloth/`.

## 3. Consequence

Re-extracting one session with current code makes it parallax-corrected
while most others stay uncorrected. The correction moves the scan by about
1 mm (ICP between the old and new ST18-01 scans: 0.92 mm translation,
0.09 deg rotation). It also changes which pixels pass the HSV skin filter
and where the ROI cuboid cuts the cloud, so the scan outline moves by a few
millimetres.

Contacts are computed between the hand mesh and the forearm mesh, so the two
must be on the same depth basis. For ST18-01 the sticker XYZ that places the
hand mesh (`handstickers/*_xyz_tracked.csv`, written 2026-05-12 through
`KinectMKV` with the default correction) is on the corrected basis. A
read-only probe read the cloud at the stored sticker pixel, 45 samples in
each of blocks 01, 08 and 18. The median distance to the stored XYZ was
1-5 mm with the correction and 8-12 mm without it. The 2025 ST18-01 forearm
was uncorrected, so the hand and the forearm were about 1 mm apart in basis.
On 2026-11-14 ST18-01 was re-extracted with the correction (plan
`fix-st18-01-forearm-cloth-segmentation.md`). Sessions whose hand motion was
regenerated after 2026-04-17 while their forearm stayed uncorrected may have
the same mismatch. That has not been checked.

## 4. Rule

- Before re-extracting a forearm, check the depth basis of that session's
  hand motion (sticker XYZ), and match it. Use `parallax_correction=False`
  only if the hand motion is uncorrected.

- Do not assume a forearm PLY is parallax-corrected because of its date.
- When a session is re-extracted, record in its plan or changelog that it
  is now corrected and the others are not.
- To make every session consistent, run
  `reextract_forearms_with_parallax.py` on every session, then
  clean, normals, mesh and registration. This needs the HSV migration of
  every `*_extraction_params.json`, because old keys now raise.
