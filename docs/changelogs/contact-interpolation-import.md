# Haonan's contact-point interpolation was imported with its history

**Date:** 2026-09-23
**Branch:** `feature/contact-interpolation`
**Plan:** [`docs/development/plans/active/contact-interpolation-import.md`](../development/plans/active/contact-interpolation-import.md)
**Knowledge-base note:** [`docs/development/knowledge-base/note-importing-collaborator-history.md`](../development/knowledge-base/note-importing-collaborator-history.md)
**Module:** `code/src/postprocessing/contact_interpolation/` (usage: its `README.md`, section *In-repo usage*)

Haonan's geodesic contact-point interpolation now lives in this repository.
His commits were imported as his own, so `git log` and `git blame` credit him.
The data files and the AI co-author trailers were removed. His branch on
origin was not touched.

Kinect runs at 30 Hz and the merged CSVs at the 1 kHz neural rate, so about 33
rows follow each Kinect anchor with no contact data. Haonan's tool fills those
rows with contacts that move along the forearm surface, on geodesic paths,
instead of the staircase that forward-filling produces. In this repository it
runs only as a **review workflow** that writes to its own folder; wiring it
into the canonical postprocessing chain waits for Basil's visual review and
gets its own plan.

## What was imported

| | |
|---|---|
| Source | `origin/dev-haonan-interpolate-contact-point` @ `e4c264950630c0d1b6fff56516273f839bc90b5e` |
| Author of the imported commits | `qsm9za <qsm9za@virginia.edu>` (Haonan) |
| Commits | **12 of 15** kept; 3 became empty after path filtering and were pruned |
| Merge | `2c40be8`, `git merge --no-ff --allow-unrelated-histories` onto `feature/contact-interpolation` |
| Tool | `git filter-repo`, in a throwaway clone under the scratchpad, never in the working repository |

The three pruned commits touched only removed paths: the `CLAUDE.md`-only
commit, the `plot_contact_depth_field.py` commit and the depth-field viewer
commit.

Kept paths, relocated:

| on Haonan's branch | in this repository |
|---|---|
| `code/surface_morph.py` | `code/src/postprocessing/contact_interpolation/surface_morph.py` |
| `code/interpolate_contact_points.py` | `code/src/postprocessing/contact_interpolation/interpolate_contact_points.py` |
| `code/interpolate_depth_field.py` | `code/src/postprocessing/contact_interpolation/interpolate_depth_field.py` |
| `code/interpolate_video.py` | `code/src/postprocessing/contact_interpolation/interpolate_video.py` (renamed to `review_video.py` in Phase 2 with `git mv`) |
| `README.md` | `code/src/postprocessing/contact_interpolation/README.md` |

The imported commits, oldest first (author dates unchanged):

```
711dd39 2026-07-31 Contact-point interpolation across kinect->neural merge gaps
d30c4a9 2026-07-31 feat: all-pairs geodesics, keep original anchors, round output
17f3869 2026-07-31 feat: add dense time column (time_nerve) to output
aee3c0f 2026-07-31 test: add interpolate_test.py + per-block verification plots
b10194d 2026-08-06 feat: 3D frame-by-frame videos of contact evolution (original vs interpolated)
af8be2b 2026-08-31 feat: confine the morph to matching contact patches (whole hand)
0895c45 2026-08-31 feat: colour video points by contact patch
0e85322 2026-08-31 feat: colour video points by patch, add anchor-aligned timeline
fe4c4e7 2026-09-04 build: pin the environment, and fix numpy's broken BLAS
02f95ee 2026-09-18 fix: follow the blocks/ move; add an inspector for blocks_rf_centered/
3b2e570 2026-09-20 refactor: extract surface_morph.py, shared by both interpolation tools
33be3a9 2026-09-20 feat: interpolate the contact depth field across merge gaps
```

Some subjects name files that were not kept (`interpolate_test.py`, the
`blocks_rf_centered/` inspector). The messages are unchanged apart from the
removed trailers; their trees hold only the kept paths.

## What was removed, and why

| removed | why |
|---|---|
| `data/` merged-data CSVs; `data/.../forearm_pointclouds` PLY, OBJ and JSON files; `plot/` PNGs (~55 MB) | Data does not belong in the repository. It lives under the project data root, and the review workflow reads it from there |
| `CLAUDE.md`, `environment.yml`, `.gitignore`, `.gitattributes` | This repository has its own. `CLAUDE.md` is gitignored here, and the environment is `requirements.txt` + `pip install -e .` |
| `code/interpolate_test.py`, `code/inspect_rf_centered.py` | Standalone helpers outside the plan's scope; the review workflow replaces them |
| `code/plot_contact_depth_field.py` | Received "as is" from a third party; not Haonan's work |
| The AI co-author trailer line of every commit message | No AI assistant may appear as an author or co-author in any git object (`CLAUDE.md`, *Authorship*). The rest of each message is unchanged |

Verified after the merge: no blob larger than 1 MB, and no `.csv`, `.ply`,
`.obj`, `.png` or `.parquet`, is reachable from the branch that was not
already reachable from `dev`; zero trailers on `dev..HEAD`:

```bash
git rev-list --objects dev..feature/contact-interpolation \
  | git cat-file --batch-check='%(objecttype) %(objectsize) %(rest)' \
  | awk '$1=="blob" && ($2>1000000 || $3 ~ /\.(csv|ply|obj|png|parquet)$/)'   # expected: nothing
git log dev..feature/contact-interpolation --format=%B | grep -ci "co-authored-by"   # expected: 0
```

## The authorship exception

`CLAUDE.md` requires every commit to be authored solely by Basil. The 12
imported commits are the one exception: they keep Haonan as author, by
Basil's explicit decision (2026-09-23), so that `git log` and `git blame`
credit the algorithm to the person who wrote it. The exception covers only
those 12 commits, reachable as the second parent of merge `2c40be8`. The merge
commit itself, and every commit after it, is Basil's.

`CLAUDE.md` is gitignored (`.gitignore:147`), so the exception written into
its *Authorship* section exists only in local copies. **The tracked record is
this changelog and the message of merge commit `2c40be8`.**

```bash
git log --format='%an <%ae>' 2c40be8^2 | sort | uniq -c   # 12 qsm9za <qsm9za@virginia.edu>
git log --format='%an' dev..feature/contact-interpolation --no-merges \
  -- code/src/postprocessing/contact_interpolation/          # Haonan's commits, then Basil's
```

## How to check that Haonan's branch is intact

No push of any kind was made. Every `dev-haonan-*` ref on origin was recorded
before the import and compared after it:

```bash
git ls-remote origin 'refs/heads/dev-haonan-*'
```

Expected output (the baseline of 2026-09-23, unchanged after the import and
again when this changelog was written):

```
523a94cb6987cff823aece2bc59239c90d6261b7	refs/heads/dev-haonan-202603
bf1d60e4d7d9c8f00bae1f9bfea0cc6e010fd912	refs/heads/dev-haonan-202609
e4c264950630c0d1b6fff56516273f839bc90b5e	refs/heads/dev-haonan-interpolate-contact-point
```

The one that matters here is `dev-haonan-interpolate-contact-point` at
`e4c264950630c0d1b6fff56516273f839bc90b5e`. The other two are listed because
the check covers every `dev-haonan-*` ref. If Haonan pushes new work, the tips
will move; that is expected and is not a sign of damage. What must never
happen is a push from this repository to any of them.

## What changed after the import (Basil's commits)

- **Fail-fast adaptation.** Package-relative imports; the pure logic split from
  Haonan's CLIs, which remain as thin wrappers with required paths. The silent
  fallbacks now raise: a non-string or malformed cell, an unreachable
  geodesic, a non-finite matching cost, a missing time column. Anchor rows are
  copied verbatim, a `contact_points_is_interpolated` flag marks the filled
  rows, and nothing is extrapolated past an anchor.
- **Frame-index gap rule.** A gap is filled only between consecutive Kinect
  frames that both hold contacts. This replaces the `--max-gap 33` row count,
  which failed on the 33-or-34-row spacing. The other gaps are counted by
  reason: `onset`, `offset`, `frame_skip`, `no_contact`.
- **On-surface check.** Every morph endpoint and filled point must lie within
  15 mm of a forearm vertex (the precedent of
  `bug-rf-explorer-nearest-vertex-distance.md`), and the PLY vertex count must
  match the parquet's `reference_ply_vertex_count`.
- **Review workflow.** `code/scripts/contact_interpolation_review.py` +
  `configs/contact_interpolation_review_dag.yaml`, registered in the launcher
  under Postprocess as *Contact Interpolation [Review]*. Per block it writes an
  interpolated CSV, a report JSON, a whole-block side-by-side review video and
  a chapters CSV; per session, a `review_index.csv` for the verdicts. Outputs
  go to `3_merged/<session>/contact_interpolation_review/` only.
- **Depth-field tool hardened** (`interpolate_depth_field.py`), as a standalone
  tool, to the contact tool's rules, and the shared rules moved to
  `interpolation_rules.py`.
- **Depth colouring.** Depth is carried through the contact morph
  (`contact_depths_interpolated`) and drawn in inferno by penetration, with
  finger patches as rings and the forearm in its real colours.
- **Tests.** `code/tests/test_contact_interpolation.py`, synthetic fixtures
  only.

## Decisions taken during implementation

All by Basil, 2026-09-23. Full text in the plan (*Decisions*).

| | decision |
|---|---|
| — | RGB panel on (`include_rgb: true`): held original, interpolated, Kinect RGB frame |
| A | An empty nearest-cluster share gets the single nearest vertex (Haonan's rule), as a documented, counted exception (`empty_share_single_vertex`). It occurs in ~29 % of the whole-hand gaps of ST13-01 block 02 |
| B | Leaving such gaps unfilled is kept as an idea: `docs/development/plans/ideas/empty-share-leave-unfilled.md` |
| C | All-pairs geodesics (~4 GB at 17 929 vertices) replaced by on-demand single-source Dijkstra in a bounded LRU cache; the values are identical |
| D | One review video per block (every touch), with a chapters CSV, instead of a stratified choice of touches |
| E | The RF-viewer camera could not be used (its settings are an analysis-stage output that does not exist in the data root); the configurable elevation/azimuth view was accepted |
| F | `interpolate_depth_field.py` hardened as a standalone tool; the ~3 % whole-hand vertex-set discrepancy with the contact tool is documented, not fixed |
| G | Depth carried through the contact morph and drawn with the depth-field viewers' convention (penetration = `-signed_depth_mm`, inferno, fixed per-block range, deepest wins) |
| H | The forearm drawn in its per-vertex PLY colours, faded 40 % towards white |
| I | Video and chapters named after the block's gesture and contact size, from the required `filename_labels` option |
| J | Rows without a nerve time (a head or tail of the block) are left out and counted (`no_nerve_time_rows`, `no_nerve_time_anchors`); a hole inside the span raises |

## Commits

```bash
git log --oneline dev..HEAD
```

At `a5c071d` (before Phase 4, tests and docs):

```
a5c071d fix(contact-interpolation): skip rows without nerve time
b6f6829 feat(contact-interpolation): label review files by touch type
9a8024a feat(contact-interpolation): colour review contacts by depth
adcae32 refactor(contact-interpolation): harden depth-field tool
3d4fa27 feat(contact-interpolation): add whole-block review harness
b82c2c6 refactor(contact-interpolation): adapt to fail-fast rules
1e0cc52 docs(contact-interpolation): record history import phase
2c40be8 merge(contact-interpolation): import Haonan's contact interpolation
33be3a9 feat: interpolate the contact depth field across merge gaps
3b2e570 refactor: extract surface_morph.py, shared by both interpolation tools
02f95ee fix: follow the blocks/ move; add an inspector for blocks_rf_centered/
fe4c4e7 build: pin the environment, and fix numpy's broken BLAS
0e85322 feat: colour video points by patch, add anchor-aligned timeline
0895c45 feat: colour video points by contact patch
af8be2b feat: confine the morph to matching contact patches (whole hand)
b10194d feat: 3D frame-by-frame videos of contact evolution (original vs interpolated)
aee3c0f test: add interpolate_test.py + per-block verification plots
17f3869 feat: add dense time column (time_nerve) to output
d30c4a9 feat: all-pairs geodesics, keep original anchors, round output
711dd39 Contact-point interpolation across kinect->neural merge gaps
```

The last 12 are Haonan's; everything from `2c40be8` up is Basil's.

## Known limitations and follow-ups

- **Not in the canonical pipeline.** Whether interpolation joins the
  `blocks_*` chain is decided after Basil's review of the videos, in its own
  plan.
- **Whole-hand vertex sets differ between the two tools on ~3 % of rows**
  (ST13-01 block 02: 1670 of 56 361 filled rows, median Jaccard 0.944): the
  depth-field tool clusters unique vertex ids after aggregation, the contact
  tool the raw CSV points. Single-finger blocks agree exactly. See
  `docs/development/plans/ideas/harden-depth-field-interpolation.md`.
- **Stale `coordinate_space` label.** The ST13-01 `blocks_rf_centered`
  parquets declare `coordinate_space: pca_calibrated`, yet their points pass
  the 15 mm check against the `forearm_rf_centered` vertices. The label looks
  stale upstream; not investigated.
- **`find_single_touches.py:37-43`** silently fills in `tap` / `normal` when
  metadata columns are missing, against the fail-fast rule. It did not trigger
  for the two review sessions. Recorded in
  `docs/development/plans/ideas/fail-fast-single-touch-metadata.md`.
- **Other `dev-haonan-*` branches** (`dev-haonan-202603`, `dev-haonan-202609`)
  were not imported. The knowledge-base note gives the recipe.
