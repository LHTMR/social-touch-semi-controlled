# Idea: Fail-Fast Single-Touch Metadata

**Date:** 2026-09-23
**Status:** Idea

## Summary

`code/scripts/_3_preprocessing/_6_metadata_matching/find_single_touches.py:37-43`
fills in `tap` for gesture type and `normal` for speed when the stimuli CSV has
no `type_metadata` / `speed_metadata` column. It logs only a warning. Downstream
stratification by gesture and speed would then silently use invented labels,
which breaks the fail-fast rule.

## Rough Approach

- Raise `ValueError` naming the stimuli file and the missing column, instead of
  building the default series.
- In the same loader (lines 30-34), a row-count mismatch between the source and
  trial CSVs is truncated to the shorter length with a warning. Decide whether
  that should raise too. It is probably the same class of silent fallback.
- Add a unit test with a stimuli CSV that lacks each column.

## Notes

- This did not trigger for 2022-06-14_ST13-01 or 2022-06-17_ST16-05, so the
  contact-interpolation review was unaffected.
- Recorded from plan `contact-interpolation-import.md` (Noted, out of scope).
