# Dev Note: Importing a collaborator's branch with its history — filter-repo + unrelated-histories merge

**Problem class:** Bringing a collaborator's work into this repository so that
`git log` and `git blame` still credit them, when their branch has no shared
history with `dev`, commits data files, uses a different layout, and carries
commit trailers this repository forbids, without ever touching their branch on
origin.

| Field | Value |
|-------|-------|
| Resolved in | merge `2c40be8` on `feature/contact-interpolation` (Haonan's contact interpolation, 12 commits) |
| Tools | `git filter-repo`, `git merge --allow-unrelated-histories` |
| Platform | Windows 11, Git Bash |
| Plan | [contact-interpolation-import.md](../plans/active/contact-interpolation-import.md) |
| Changelog | [contact-interpolation-import.md](../../changelogs/contact-interpolation-import.md) |

---

## 1. Symptom

Haonan's work sat on `origin/dev-haonan-interpolate-contact-point` (15
commits, tip `e4c2649`):

- an **orphan branch**: no common ancestor with `dev`;
- **~55 MB of data** committed (merged CSVs, forearm PLY/OBJ/JSON, plot PNGs);
- a flat layout (`code/*.py`, `README.md` at the root) instead of
  `code/src/<package>/`;
- **`Co-Authored-By:` trailers** naming an AI assistant, which `CLAUDE.md`
  forbids in any git object;
- its own `CLAUDE.md`, `environment.yml`, `.gitignore` and `.gitattributes`.

The requirement was to keep his authorship and author dates on every
algorithm commit, drop everything else, and leave his branch on origin exactly
as it was.

---

## 2. Investigation

| Option | Outcome |
|--------|---------|
| Copy the files into one Basil commit, credit in docstrings | Keeps the authorship rule as is, but `blame` shows Basil and the per-commit provenance is lost. Rejected |
| `git subtree add` of the branch | Brings in the 55 MB and the trailers; paths are not moved, so `blame --follow` is weak. Rejected |
| `git filter-repo` in a throwaway clone, then `merge --no-ff --allow-unrelated-histories` | Authorship, dates and blame kept; data and trailers gone; origin untouched. **Chosen** |

Running the chosen recipe as first planned hit five surprises, listed in
section 4.

---

## 3. Root Cause

Git has no "import these commits, minus those files and lines" operation.
Changing a commit's tree or message changes its hash, so a cleaned import is
necessarily a **rewrite**: new commits with the same author, author date and
(mostly) the same message. A rewrite is safe only where nothing can be pushed
back. That means a separate clone, never the working repository, where
`git filter-repo` would rewrite every branch.

Because the rewritten commits have no ancestor in `dev`, they can only be
joined with `--allow-unrelated-histories`. `--no-ff` keeps the join visible as
one merge commit: Basil's, carrying the import record.

---

## 4. Architecture Constraints

What broke the plan's first version of the recipe, and what was done instead:

1. **filter-repo refuses to run without `origin`.** The plan removed `origin`
   from the clone before filtering, so it could never push back. But
   filter-repo's fresh-clone check expects exactly one remote, `origin`, and
   aborts otherwise. Passing `--force` would silence that check, which is the
   check that protects a non-fresh repository, so `--force` stays forbidden.
   **Instead:** keep `origin` and point its **push URL** at a path that does
   not exist (`git remote set-url --push origin <nonexistent path>`). Fetches
   still work, and any push fails.
2. **`core.longpaths` was needed in the clone.** The branch holds data files
   under deep paths, which run into Windows' path-length limit when the clone
   is checked out. Set it for the clone only (`git clone -c
   core.longpaths=true ...`), not globally.
3. **filter-repo removes `origin` itself at the end.** After rewriting, the
   clone has no remote at all. The point-the-push-URL-away step is therefore
   only needed for the window before and during the run.
4. **Empty commits are pruned.** Commits that touched only removed paths
   become empty, and filter-repo drops them (`--prune-empty` defaults to
   `auto`). Here 3 of 15 disappeared: the `CLAUDE.md`-only commit, the
   `plot_contact_depth_field.py` commit and the depth-field viewer commit. The
   imported count must be read from the result, not assumed.
5. **A merge message that contains the literal trailer phrase fails the
   zero-trailer check.** The check is
   `git log dev..HEAD --format=%B | grep -ci "co-authored-by"`, and it reads
   the merge message too. A merge message that *explains* the removal using the
   literal trailer text counts as a hit. Describe it in other words ("the AI
   co-author trailers were stripped").

Other constraints that held:

- `--path` filters on the **original** paths; `--path-rename` is applied after
  it. Check the result with `--dry-run` before the real run.
- `CLAUDE.md` is gitignored (`.gitignore:147`), so an authorship exception
  written there is local only. The tracked record must be the merge commit
  message plus a changelog.
- Merges use `--no-ff` (`CLAUDE.md`, *Merge rule*), and the pre-commit hooks
  block only `main` / `dev`, so the merge goes on a feature branch.

---

## 5. Fix Applied

The recipe as it ran for Haonan's branch. Each destructive step was approved
by Basil before it ran.

```bash
# 0. Baseline of every collaborator ref on origin (read-only).
git ls-remote origin 'refs/heads/dev-haonan-*' > "$SCRATCH/haonan-refs-baseline.txt"

# 1. Throwaway clone, single branch, long paths enabled, push disabled.
S="$SCRATCH/haonan-import"
git clone --no-local --single-branch --branch dev-haonan-interpolate-contact-point \
    -c core.longpaths=true git@github.com:LHTMR/social-touch-semi-controlled.git "$S"
git -C "$S" remote set-url --push origin "$SCRATCH/no-such-repo"   # any push fails

# 2. Dry run, inspect, then the real run (same arguments without --dry-run).
cd "$S"
git filter-repo --dry-run \
  --path code/surface_morph.py --path code/interpolate_contact_points.py \
  --path code/interpolate_depth_field.py --path code/interpolate_video.py \
  --path README.md \
  --path-rename code/:code/src/postprocessing/contact_interpolation/ \
  --path-rename README.md:code/src/postprocessing/contact_interpolation/README.md \
  --message-callback 'import re; return re.sub(rb"(?mi)^co-authored-by:.*\n?", b"", message).rstrip() + b"\n"'
git log --format='%h %an %ad %s' --date=short --name-only   # after the real run: survivors, paths

# 3. In the working repository: clean tree, local-only ref, merge.
git status                                  # only known untracked files
git fetch "$S" dev-haonan-interpolate-contact-point:import/haonan-contact-interpolation
git switch -c feature/contact-interpolation dev
git merge --no-ff --allow-unrelated-histories import/haonan-contact-interpolation \
  -F merge-msg.txt                          # source tip, count, removed paths, the exception

# 4. Clean up and re-check.
git branch -D import/haonan-contact-interpolation   # local temp ref only
rm -rf "$S"
git ls-remote origin 'refs/heads/dev-haonan-*' | diff - "$SCRATCH/haonan-refs-baseline.txt"
```

The merge message (`2c40be8`) names the source ref and full hash, the author,
the number of commits imported and pruned, every kept path with its new
location, every removed path, and the authorship exception with its reason.

---

## 6. Reusable Pattern

**Safety checks: all must pass.**

- [ ] `git ls-remote origin 'refs/heads/<prefix>-*'` saved **before** anything
      else, and diffed against a fresh `ls-remote` **after** the merge. The
      output must be identical (a tip may move only if the collaborator pushed
      in between; check with them before assuming anything).
- [ ] The rewrite runs only in a scratchpad clone, never in the working
      repository, and never with `--force`.
- [ ] The clone's push URL points to a path that does not exist before
      filter-repo runs.
- [ ] Nothing is pushed. The fetch into the working repository goes to a local
      ref that is deleted after the merge.
- [ ] `git log --format='%an <%ae>' <merge>^2 | sort | uniq -c` shows only the
      collaborator.
- [ ] `git log dev..HEAD --format=%B | grep -ci "co-authored-by"` returns `0`
      (merge message included).
- [ ] No blob over 1 MB and no data extension is new relative to `dev`:
      `git rev-list --objects dev..HEAD | git cat-file --batch-check='%(objecttype) %(objectsize) %(rest)'`.
- [ ] `pytest` passes after the merge commit.

**Reusing it for another `dev-haonan-*` branch** (`dev-haonan-202603`,
`dev-haonan-202609` are not imported yet):

1. List what the branch holds: `git log --stat origin/<branch>` and
   `git ls-tree -r --name-only origin/<branch>`. Pick the paths to keep; data,
   environment files, `CLAUDE.md` and third-party files stay out.
2. Choose the target package under `code/src/` and write one `--path` per kept
   file and one `--path-rename` per move.
3. Keep the `--message-callback` as is. It removes only trailer lines.
4. Run the dry run, read the surviving commit list, then run for real. Expect
   pruned commits.
5. Write the merge message to a file first and grep it for the trailer phrase
   before merging.
6. **The authorship exception is per import.** Basil decides it each time.
   Record it in the merge message and in a changelog under `docs/changelogs/`,
   since `CLAUDE.md` is not tracked. It covers exactly that merge's second
   parent.
7. Follow-up commits (package imports, fail-fast adaptation, tests) are
   Basil's, one concern per commit, as usual.

---

## 7. References

- Plan: [contact-interpolation-import.md](../plans/active/contact-interpolation-import.md), *Approach A* and Phase 1
- Changelog: [contact-interpolation-import.md](../../changelogs/contact-interpolation-import.md), including the expected `ls-remote` output
- Merge commit: `2c40be8` (message = the import record)
- Related: [note-git-merge-autonomous-fast-forward.md](note-git-merge-autonomous-fast-forward.md) (why `--no-ff`, and `git status` before any working-tree operation)
- `git filter-repo` manual: fresh-clone check, `--path`, `--path-rename`, `--message-callback`, `--prune-empty`
