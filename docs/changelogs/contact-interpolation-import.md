# Haonan's contact-point interpolation was imported with its history

**Date:** 2026-09-23 (import and review harness); updated 2026-09-24 (pipeline stage, within-touch rule, final recompute)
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
is the canonical postprocessing stage **`interpolate_contacts_on_forearm`**,
between `center_on_receptive_field` and `aggregate_session`, writing
`3_merged/<session>/blocks_contact_interpolated/`. It fills a gap only inside
one validated touch (Decision 54). A separate **review workflow** renders
side-by-side videos from the stage's outputs for Basil to judge by eye. All 11
checked sessions (99 blocks) were recomputed and verified on 2026-09-24.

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
| `data/` merged-data CSVs; `data/.../forearm_pointclouds` PLY, OBJ and JSON files; `plot/` PNGs (~55 MB) | Data does not belong in the repository. It lives under the project data root, and the pipeline stage and the review workflow read it from there |
| `CLAUDE.md`, `environment.yml`, `.gitignore`, `.gitattributes` | This repository has its own. `CLAUDE.md` is gitignored here, and the environment is `requirements.txt` + `pip install -e .` |
| `code/interpolate_test.py`, `code/inspect_rf_centered.py` | Standalone helpers outside the plan's scope; the review workflow replaces them |
| `code/plot_contact_depth_field.py` | Received "as is" from a third party; not Haonan's work |
| The AI co-author trailer line of every commit message | No AI assistant may appear as an author or co-author in any git object (`CLAUDE.md`, *Authorship*). The rest of each message is unchanged |

Verified after the merge: no blob larger than 1 MB, and no `.csv`, `.ply`,
`.obj`, `.png` or `.parquet`, is reachable from the branch that was not
already reachable from `dev`; zero trailers on `dev..HEAD`. Both checks were
run again on 2026-09-24 at `1c3f6dc`, with the same result (largest new blob:
the plan, 127 kB):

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

Expected output (the baseline of 2026-09-23, unchanged after the import, when
this changelog was first written, and again on 2026-09-24 at `1c3f6dc`):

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
- **Within-touch rule (Decision 54).** A read-only check found that the gap
  rule never read `single_touch_id`: in ST13-01, ST14-02 and ST16-05, 16–26 %
  of the interpolated rows lay outside any touch, and some gaps bridged two
  touches. A required option `touch_scope: within_touch | any` (no default)
  now decides. `within_touch`, shipped in both the postprocess and the review
  YAML, fills a gap only when both anchors carry the same `single_touch_id`
  > 0; every other gap that passes the frame and contact rule is left empty and
  counted as `touch_boundary`. `any` reproduces the earlier rule exactly. A
  missing, non-integer or negative label on an anchor row raises.
- **On-surface check.** Every morph endpoint and filled point must lie within
  15 mm of a forearm vertex (the precedent of
  `bug-rf-explorer-nearest-vertex-distance.md`), and the PLY vertex count must
  match the parquet's `reference_ply_vertex_count`.
- **Rows without a nerve time (Decisions J, P).** A contiguous head or tail of
  a block without `time_nerve` (NaN, or a leading run of exact zeros) is
  neither interpolated nor rendered, and is counted as `no_nerve_time_rows` /
  `no_nerve_time_anchors`. A hole inside the span raises.
- **Pipeline stage `interpolate_contacts_on_forearm` (Decisions L–S).** Wired
  into `postprocess_workflow_kinect_auto.py` and
  `configs/postprocess_workflow_kinect_auto_dag.yaml` between
  `center_on_receptive_field` and `aggregate_session`. It reads
  `blocks_rf_centered/` and `forearm_rf_centered/<session>_forearm.ply` and
  writes, per block, to `3_merged/<session>/blocks_contact_interpolated/`:
  - the block CSV under its input name, byte-identical to the input except two
    appended columns: `contact_points_is_interpolated` (bool, the filled rows)
    and `in_valid_touch` (int: 0 outside a validated touch, otherwise the touch
    id, carried forward from each anchor onto the 1 kHz rows).
    `contact_points` is never rewritten;
  - the measured depth-field sidecar `_contact_depth_field_pca-xyz.parquet`, as
    a byte copy;
  - `<block>_contact_depth_field_interpolated_pca-xyz.parquet`, schema
    `contact_depth_field_interpolated` **v3**: one entry per (row, vertex),
    with `row`, `time_nerve`, `x/y/z`, `signed_depth_mm`, `vertex_id`,
    `is_measured` and `touch_id` (= the row's `in_valid_touch`). Measured
    entries are the sidecar's rows verbatim; filled entries carry the
    geodesic positions and the blended, deepest-wins depths;
  - `<block>_merged_data_pca-xyz_interpolation_report.json` (gap counts with
    `touch_boundary`, `n_rows_in_valid_touch`, parameters, source commit
    `e4c2649`).

  The CSV and the parquet are built from one morph table and checked against
  each other row by row. The stage and the review harness share
  `InterpolationParams`, with the same option names and values.
- **`aggregate_session` (Decision N).** It now reads
  `blocks_contact_interpolated/`, so the aggregated session CSV carries both
  new columns, and it also writes
  `<session>_semicontrolled_aggregated_contact_depth_field_interpolated.parquet`,
  schema `contact_depth_field_interpolated_session` **v2** (blocks
  concatenated, with `block_order_id` and `row` per block). It keeps the PLY
  copy (with `shutil.copyfile`, so the copy is never older than its inputs),
  puts the parquets and the PLY in its up-to-date check, and raises on an
  empty list, an unreadable block, a name without `block-order-NN` or a
  missing PLY. The readers accept only block v3 and session v2, and ask for a
  recompute on anything older.
- **Workflow guard (Decision O).** An empty input list raises inside the
  executor, so a skipped stage is never marked completed. A failed session no
  longer stops the batch: the other sessions run, then the batch raises with a
  failure summary.
- **RF passthrough copies (Decision T).** In the 7 sessions where RF centring
  finds no cluster, `center_on_receptive_field` passes the PCA-calibrated data
  through. It copied the files with `shutil.copy2`, which keeps the source's
  modification time, so the stage looked stale on every run. It now uses
  `shutil.copyfile`, and the stage stays up to date after one re-run.
- **Memory-bounded streaming (Decision U).** The first recompute was killed
  for low memory in ST16-05 block 12 (~140–160 M parquet rows at ~380–480 B
  per row). The stage now streams the morph in chunks of 2 M entries, checks
  and writes each chunk, and spills to a temporary Arrow file until the
  metadata is known. `aggregate_session` streams the session parquet in
  batches and writes the session CSV one block at a time. No output value
  changes (the re-run parquets are byte-identical), and peak memory no longer
  grows with the block.
- **Review workflow.** `code/scripts/contact_interpolation_review.py` +
  `configs/contact_interpolation_review_dag.yaml`, registered in the launcher
  under Postprocess as *Contact Interpolation [Review]*. Per block it writes a
  whole-block side-by-side review video and a chapters CSV; per session, a
  `review_index.csv` for the verdicts. Outputs go to
  `3_merged/<session>/contact_interpolation_review/` only.
  - **Review from the stage's outputs (Decision 39).** A required option
    `source: review_interpolation | pipeline_stage`. With `pipeline_stage` the
    harness runs no interpolation: it renders exactly what
    `interpolate_contacts_on_forearm` wrote, after checking the stage CSV,
    parquet, sidecar and report against each other, and reads the parquet one
    row group at a time. With `review_interpolation` it interpolates into its
    own folder, as before.
  - **Max-speed videos (Decisions 42–46).** A required option
    `touch_filter: {speed: all | session_max}`. With `session_max`, a block's
    video holds only its touches at the session's highest `speed_metadata`
    (24, 18 or 9 cm/s depending on the session), back to back with separator
    cards. File names carry a speed tag (`..._max24cms_review.mp4`), the index
    is `review_index_max_speed.csv`, and a block without such a touch gets an
    index row with a `skip_reason`. `speed: all` renders as before.
  - **Per-session camera (Decision K)** from the forearm's principal axes, and
    a review trail and ring palette kept distinct from the depth colours
    (Decisions 52–53).
- **Depth-field tool hardened** (`interpolate_depth_field.py`), as a standalone
  tool, to the contact tool's rules, and the shared rules moved to
  `interpolation_rules.py`. The pipeline does not use it.
- **Depth colouring.** Depth is carried through the contact morph
  (`contact_depths_interpolated`) and drawn in inferno by penetration, with
  finger patches as rings and the forearm in its real colours.
- **Tests.** `code/tests/test_contact_interpolation.py` and
  `code/tests/test_postprocess_contact_interpolation_stage.py`, synthetic
  fixtures only. Full suite at `1c3f6dc`: 1 017 passed, 7 skipped.

## Final recompute (2026-09-24)

`interpolate_contacts_on_forearm` was rerun with `force_processing: true` on
the 11 `valid_configs_ST*` sessions of the postprocess DAG YAML, then
`aggregate_session`, at `23f4382` (3 h 30 min wall, exit 0). Every earlier
stage logged up to date. A read-only verification script checked all 11
sessions and 99 blocks with 0 failures: CSV text identity plus the two
columns, `in_valid_touch` against `single_touch_id`, no interpolated row
outside a touch, parquet `touch_id` against the CSV, the sidecar byte copy,
the reports, the session parquets and the aggregated CSVs. Only block v3 and
session v2 parquets remain.

| | total over the 11 sessions |
|---|---|
| blocks | 99 |
| rows | 6 798 337 |
| rows interpolated | 2 919 106 (3 661 877 before Decision 54, −20.3 %) |
| gaps filled | 90 282 (113 254 before Decision 54) |
| `touch_boundary` | 22 972 (the difference: no gap is filled now that was not filled before) |
| onset / offset / frame_skip / no_contact | 3 664 / 3 625 / 0 / 82 173 |
| `empty_share_single_vertex` | 6 929 |
| no-nerve-time rows / anchors | 38 477 / 1 135 |
| interpolated parquet entries | 1 047 143 351 |
| block parquets / session parquets | 9.75 GB / 9.79 GB |
| stage runtime | 3.32 h (peak RSS 3.47 GB) |

The max-speed review videos of all 11 sessions were then rendered from these
outputs (`source: pipeline_stage`, `touch_filter.speed: session_max`): 99
blocks gave 26 videos (73 blocks have no touch at the session max speed),
2 118 touches, 79.0 min of video, 2.01 GB. The per-session tables are in the
plan, Phase 6.

## Decisions taken during implementation

By Basil, or by the orchestrator under Basil's standing authorisation,
2026-09-23 and 2026-09-24. Full text in the plan (*Decisions*).

| | decision |
|---|---|
| — | RGB panel on (`include_rgb: true`): held original, interpolated, Kinect RGB frame |
| A | An empty nearest-cluster share gets the single nearest vertex (Haonan's rule), as a documented, counted exception (`empty_share_single_vertex`). It occurs in ~29 % of the whole-hand gaps of ST13-01 block 02 |
| B | Leaving such gaps unfilled is kept as an idea: `docs/development/plans/ideas/empty-share-leave-unfilled.md` |
| C | All-pairs geodesics (~4 GB at 17 929 vertices) replaced by on-demand single-source Dijkstra in a bounded LRU cache; the values are identical |
| D | One review video per block (every touch), with a chapters CSV, instead of a stratified choice of touches |
| E | The RF-viewer camera could not be used (its settings are an analysis-stage output that does not exist in the data root); superseded by K |
| F | `interpolate_depth_field.py` hardened as a standalone tool; the ~3 % whole-hand vertex-set discrepancy with the contact tool is documented, not fixed |
| G | Depth carried through the contact morph and drawn with the depth-field viewers' convention (penetration = `-signed_depth_mm`, inferno, fixed per-block range, deepest wins) |
| H | The forearm drawn in its per-vertex PLY colours, faded 40 % towards white |
| I | Video and chapters named after the block's gesture and contact size, from the required `filename_labels` option |
| J | Rows without a nerve time (a head or tail of the block) are left out and counted (`no_nerve_time_rows`, `no_nerve_time_anchors`); a hole inside the span raises |
| K | Review camera computed once per session from the forearm's principal axes (`auto_pca`), with per-session overrides |
| L | Canonical stage `interpolate_contacts_on_forearm` between `center_on_receptive_field` and `aggregate_session`; output folder `blocks_contact_interpolated/` |
| M | Per-block outputs: CSV with the flag column, sidecar byte copy, interpolated parquet built from the morph table, report |
| N | `aggregate_session` reads the stage, writes the session parquet, and raises on its former silent paths |
| O | Workflow: an empty list raises; a failed session fails the batch after the others ran |
| P | A leading run of `time_nerve == 0.0` counts as no nerve time (extends J) |
| Q | The postprocessing viewers are not extended; idea note `viewer-contact-interpolated-stage.md` |
| R | The ST13-01 `coordinate_space: pca_calibrated` label is correct by design, not stale (RF-centring passthrough) |
| S | The checked set is the 11 sessions already listed in the postprocess DAG YAML |
| T | RF passthrough copies use `shutil.copyfile`, so they stay up to date |
| U | Stage and aggregation stream in bounded chunks; outputs unchanged |
| 39 | The review renders from the stage's outputs (`source: pipeline_stage`) or interpolates itself (`review_interpolation`) |
| 41 | The RGB MP4 of every block is checked before the render; all were present, so no override option was added |
| 42–46 | Max-speed review videos: session max speed, touches back to back with separator cards, `skip_reason` for blocks without one, speed-tagged names and index, bounded row-group reads |
| 52–53 | Review trail and ring palette made distinct from the depth colours (recorded in commit `60ad557` and the tests, not in the plan) |
| 54 | Interpolate only within one validated touch; `in_valid_touch`, `touch_id`, block parquet v3, session parquet v2; full recompute |

Numbers between 39 and 57 that are not listed here have no recorded decision,
in the plan or in the commit messages.

## Commits

```bash
git log --oneline dev..HEAD
```

At `1c3f6dc`:

```
1c3f6dc docs(contact-interpolation): record final recompute and videos
23f4382 feat(postprocessing): interpolate contacts within valid touches only
60ad557 fix(contact-interpolation): make review trail distinct from contacts
c252e5c test(contact-interpolation): pin shipped two-finger label
609b3b4 fix(contact-interpolation): label two-finger-pad blocks
4da4ab6 feat(contact-interpolation): add max-speed review videos
2d233b8 feat(contact-interpolation): render review from stage outputs
3876e32 perf(postprocessing): bound contact interpolation memory
010dac6 fix(postprocessing): keep RF passthrough outputs up to date
a527a75 feat(postprocessing): add contact interpolation stage
b8e4e0e feat(contact-interpolation): compute review camera per session
d833338 docs(contact-interpolation): add usage docs, changelog and tests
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

- **Visual review pending.** The max-speed videos (`review_index_max_speed.csv`
  in each session's `contact_interpolation_review/`) await Basil's verdicts.
- **Viewers.** The postprocessing viewers do not list the new stage yet
  (Decision Q; `docs/development/plans/ideas/viewer-contact-interpolated-stage.md`).
- **Output size.** The interpolated parquets are ~20–25× the measured
  sidecars: 9.75 GB of block parquets and 9.79 GB of session parquets over the
  11 sessions.
- **Whole-hand vertex sets differ between the two tools on ~3 % of rows**
  (ST13-01 block 02: 1670 of 56 361 filled rows, median Jaccard 0.944): the
  depth-field tool clusters unique vertex ids after aggregation, the contact
  tool the raw CSV points. Single-finger blocks agree exactly. The pipeline
  uses the contact tool only. See
  `docs/development/plans/ideas/harden-depth-field-interpolation.md`.
- **`find_single_touches.py:37-43`** silently fills in `tap` / `normal` when
  metadata columns are missing, against the fail-fast rule. It did not trigger
  for the checked sessions. Recorded in
  `docs/development/plans/ideas/fail-fast-single-touch-metadata.md`.
- **Other `dev-haonan-*` branches** (`dev-haonan-202603`, `dev-haonan-202609`)
  were not imported. The knowledge-base note gives the recipe.
