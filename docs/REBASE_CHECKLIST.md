# Rebase checklist: Phase 4 PR stack

The Phase 4 / standalone work is a chain of stacked PRs (#39, #43–#64), each
branched from the previous PR's branch while `main` kept moving. This file is
the merge-time companion: it records what the stack touches, what `main`
changed underneath it, and the follow-ups that must land together with the
rebase. Everything below was verified by diffing the trees on 2026-11-29
(stack tip `eb5deb5` vs `main` `87f08f4` vs stack root `b7f7356`).

Status: PENDING — this tree does not yet contain main's chunkwise/precision/
benchmark work (`kda/chunkwise.py` is absent). When the rebase lands, update
this status and tick the follow-ups below; `tests/test_rebase_checklist.py`
enforces it.

## What the stack changes

Only two pre-existing files — everything else in the stack is newly added:

- `docs/PROJECT.md` — board rows marked in progress. `main` has not touched
  this file since the stack root; take the stack's version.
- `kda/__init__.py` — adds the `kda.variants` re-exports
  (`DeltaMemoryOutput`, `DeltaMemoryVariant`, `available_variants`,
  `create_variant`). Purely additive.

## What main changed since the stack root (b7f7356 → 87f08f4)

- New modules: `kda/chunkwise.py` (exact chunkwise DPLR parallel form) and
  `kda/precision.py` (block-scaled FP8 state utilities).
- New docs/examples/tests: `docs/CHUNKWISE.md`, `examples/benchmark.py`,
  `tests/test_chunkwise.py`, `tests/test_packaging.py`, `results.md`, and
  `.github/workflows/` (CI).
- `kda/__init__.py`: version 0.1.0 → 0.2.0 plus the chunkwise/precision
  exports. Main's hunk and the stack's hunk are additive on different lines,
  so the 3-way merge is trivial: keep `__version__ = "0.2.0"` and union both
  import blocks and both `__all__` extensions.
- `setup.py`: rewritten to read the distribution version dynamically from
  `kda/__init__.py`, making the package `__init__` the single source of
  truth (the 0.1.0/0.2.0 drift between the two files motivated this).
- `CONTRIBUTING.md`, `README.md`, `docs/METHODS.md`, `docs/TESTING.md`,
  `kda/attention.py`, `kda/core.py`, `tests/test_attention.py`,
  `tests/test_kda_core.py`: main-side edits only — the stack never touches
  these files, so they merge by taking main's version.

## Merge order

Merge the stack oldest-first (#39, then #43 through #64). Each PR's base is
the previous PR's branch, so after every merge the next PR must be
re-targeted onto the new tip (or the remaining chain rebased in one pass).

## Follow-ups that land with the rebase

The suite is wired to fail until each item is done — that is deliberate;
fix the code, not the guard.

1. **Index `examples/benchmark.py`.** Add a row to `examples/README.md`
   (the "Other" table) and bump the row count in
   `tests/test_examples_readme.py::test_phase4_table_structure` from 12 to
   13. `test_every_example_script_is_listed` fails until the row exists.
2. **Reconcile the version metadata.** The stack's `pyproject.toml` pins
   `version = "0.1.0"` and its `setup.py` hardcodes 0.1.0, while main's
   `setup.py` derives the version from `kda/__init__.py` (0.2.0). At rebase:
   adopt main's dynamic `setup.py`, set `pyproject.toml` to `0.2.0` (or
   declare `dynamic = ["version"]`), and rework
   `tests/test_pyproject_packaging.py` — its ast-based guard expects a
   literal `version=` kwarg in `setup.py`, which the dynamic read no longer
   provides. Both `tests/test_packaging.py` (main) and
   `tests/test_pyproject_packaging.py` (stack) must pass afterwards.
3. **Re-verify packaging end to end.** Clean-venv `pip install -e .` must
   succeed and `importlib.metadata.version("kda-delta-attention")` must
   equal `kda.__version__`.
4. **Re-run the full suite** (`python -m pytest tests/ -q`); the combined
   tree adds main's chunkwise/precision/packaging tests on top of the
   stack's, so the count grows on both sides.
5. **Update this checklist** — clear the PENDING marker and tick the items.
