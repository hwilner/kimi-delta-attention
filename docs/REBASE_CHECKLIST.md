# Rebase checklist: Phase 4 PR stack

The Phase 4 / standalone work is a chain of stacked PRs (#39, #43–#75), each
branched from the previous PR's branch while `main` kept moving. This file is
the merge-time companion: it records what the stack touches, what `main`
changed underneath it, and the follow-ups that must land together with the
rebase. The merge analysis below was verified by diffing the trees on
2026-11-29 (stack tip `eb5deb5` vs `main` `87f08f4` vs stack root `b7f7356`),
re-verified on 2026-12-04 (stack tip `fdb51e9`), and re-verified again on
2026-12-05: `main` is unchanged at `87f08f4`, and the three PRs added since
(#65 — this checklist —, #66 — board ready-table sync —, and #67 —
merge-order table + guards) are docs/tests-only, so the
two-pre-existing-files scope still holds (stack tip `e2b6a54`). Re-verified
once more on 2026-12-06: `main` is still `87f08f4`, and the PR added since —
#68 (#67's merge-order row + the board-to-map coverage guard) — is likewise
docs/tests-only, so the scope statement continues to hold (stack tip
`4c86e90`). Re-verified once more on 2026-12-09: `main` is still `87f08f4`,
and the PR added since — #69 (#68's merge-order row + the branch-uniqueness
guard) — is likewise docs/tests-only, so the scope statement continues to
hold (stack tip `4e10848`). Re-verified once more on 2026-12-10: `main` is
still `87f08f4`, and the PR added since — #70 (#69's merge-order row + the
Lands-column live-card guard) — is likewise docs/tests-only, so the scope
statement continues to hold (stack tip `b082a3b`).

Re-verified on 2026-12-24 (stack tip `35a56f1` vs `main` `e86f971`): `main`
has moved past `87f08f4` for the first time since this checklist was written.
The new main-side changes are documentation-only (`README.md`,
`docs/PROJECT.md`, and new `docs/RESULTS.md`), but `docs/PROJECT.md` now
overlaps a file the stack edits, so the old "take the stack's version" board
guidance no longer holds. A rehearsal merge of `main` + the stack produced
line-level conflicts in `CONTRIBUTING.md` and `docs/PROJECT.md` (both
resolvable; `kda/__init__.py` still merges cleanly). With those two files
resolved, the combined tree ran 321 passed / 7 failed / 1 skipped: the known
benchmark-index, version-metadata, and checklist-pending tripwires, plus the
API-reference guard noticing main's four new public exports. Re-verified
once more on 2026-12-26: `main` is still `e86f971`, and the PR added since —
#72 (#71's merge-order row + the current-main overlap docs/guards) — is
likewise docs/tests-only, so the scope statement continues to hold (stack tip
`4febeec`). Re-verified once more on 2026-12-27: `main` is still `e86f971`,
and the PR added since — #73 (#72's merge-order row + the per-row predecessor
guard) — is likewise docs/tests-only, so the scope statement continues to hold
(stack tip `9c11a36`). Re-verified once more on 2026-12-30: `main` is still
`e86f971`, and the PR added since — #74 (#73's merge-order row + the
non-empty slug guard) — is likewise docs/tests-only, so the scope statement
continues to hold (stack tip `9e22118`). Re-verified once more on 2027-01-02:
`main` is still `e86f971`, and the PR added since — #75 (#74's merge-order
row + the no-forward-refs guard) — is likewise docs/tests-only, so the scope
statement continues to hold (stack tip `266c9f4`).

Status: PENDING — this tree does not yet contain main's chunkwise/precision/
benchmark work (`kda/chunkwise.py` is absent). When the rebase lands, update
this status and tick the follow-ups below; `tests/test_rebase_checklist.py`
enforces it.

## What the stack changes

Only three pre-existing files — everything else in the stack is newly added:

- `docs/PROJECT.md` — Phase 4 and standalone board rows marked in progress,
  plus links to the examples index and checked-in Phase 4 report. `main` now
  edits this file too (see below), so do not blindly take either side.
- `kda/__init__.py` — adds the `kda.variants` re-exports
  (`DeltaMemoryOutput`, `DeltaMemoryVariant`, `available_variants`,
  `create_variant`). Purely additive.
- `CONTRIBUTING.md` — adds the bullet linking this rebase checklist. Main
  edits the adjacent CI-equivalent bullet, so merge both changes.

## What main changed since the stack root (b7f7356 → e86f971)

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
- `README.md`, `docs/METHODS.md`, `docs/TESTING.md`, `kda/attention.py`,
  `kda/core.py`, `tests/test_attention.py`, `tests/test_kda_core.py`:
  main-side edits only — the stack never touches these files, so they merge
  by taking main's version.
- `CONTRIBUTING.md`: main extends the CI-equivalent bullet to mention
  `.github/workflows/ci.yml`; the stack adds the adjacent checklist bullet.
  The lines are close enough to require a small manual merge.
- `README.md` at `e86f971`: new Introduction, Extended Introduction,
  Materials and Methods, and Results sections pointing to
  `docs/INTRODUCTION.md` and `docs/RESULTS.md`. The stack does not touch
  `README.md`.
- `docs/RESULTS.md` at `e86f971`: new paper-style, human-curated results
  register. No file-level conflict; the stack's `docs/PHASE4_RESULTS.md`
  remains the generated Phase 4 experiment report.
- `docs/PROJECT.md` at `e86f971`: main adds its own Phase 4 epic table and
  the systems/cross-domain cards #41/#42/#40. This overlaps the stack's
  Phase 4 board edits, so the rebase needs a semantic 3-way merge: keep
  main's owner-tracked intro/cadence and systems cards, keep the stack's
  in-progress statuses and examples/report links, and reconcile dependency
  wording deliberately.

## Merge order

Merge the stack oldest-first (#39, then #43 through #75). Each PR's base is
the previous PR's branch, so after every merge the next PR must be
re-targeted onto the new tip (or the remaining chain rebased in one pass).
There are no PRs numbered #40–#42 in the chain — it goes #39 → #43.

| PR | Branch | Lands |
|---|---|---|
| #39 | `research/phase4-interface-tasks` | #26/#35: variant interface + registry; key-collision/overwrite task generators |
| #43 | `research/phase4-kda-rls-lite` | #36: KDA-RLS-lite (evidence-modulated beta) |
| #44 | `research/phase4-precision-gated` | #33: diagonal precision-gated KDA |
| #45 | `research/phase4-diagnostics` | #27: state/gate diagnostics |
| #46 | `research/phase4-reference-baselines` | #37: GDN-2 + EDA reference baselines |
| #47 | `research/phase4-calibration` | #28: calibration experiment |
| #48 | `research/phase4-hybrid-routing` | #38: adaptive hybrid-routing prototype |
| #49 | `research/phase4-results-report` | #34: results report + pre-registered configs |
| #50 | `research/phase4-calibration-robustness` | calibration robustness grid (extends #28) |
| #51 | `research/phase4-precision-gated-ablation` | precision-gated hyperparameter ablation (extends #33) |
| #52 | `research/phase4-routing-robustness` | routing robustness grid (extends #38) |
| #53 | `research/phase4-report-consistency` | cross-experiment report consistency checker |
| #54 | `research/phase4-rls-lite-ablation` | RLS-lite hyperparameter ablation (extends #36) |
| #55 | `research/phase4-report-consistency-rls` | checker covers the RLS-lite default cell |
| #56 | `research/phase4-report-ablation-section` | ablation grids folded into the report |
| #57 | `research/phase4-report-table-audit` | audit for the remaining report tables |
| #58 | `research/phase4-report-regime-grids` | #50/#52 regime grids folded into the report |
| #59 | `research/phase4-score-quantization` | score quantization for cross-build reproduction |
| #60 | `research/phase4-examples-index` | `examples/README.md` index + sync guards |
| #61 | `research/phase4-project-board-links` | board links to the examples index and the report |
| #62 | `research/phase0-memory-walkthrough` | #17: memory/latency walkthrough example |
| #63 | `research/phase0-api-reference` | #18: `docs/API_REFERENCE.md` |
| #64 | `research/phase0-pyproject-packaging` | #16: `pyproject.toml` + centralized pytest config |
| #65 | `research/phase4-rebase-checklist` | this checklist + #18 board status fix |
| #66 | `research/phase4-board-ready-table-sync` | PROJECT.md ready-table sync + board guards |
| #67 | `research/phase4-rebase-checklist-merge-order` | this merge-order table + stack-map guards |
| #68 | `research/phase4-checklist-pr67-row-coverage-guard` | merge-order row for #67 + board-to-map coverage guard |
| #69 | `research/phase4-checklist-pr68-row-branch-unique` | merge-order row for #68 + branch-uniqueness guard |
| #70 | `research/phase4-checklist-pr69-row-lands-guard` | merge-order row for #69 + Lands-column live-card guard |
| #71 | `research/phase4-checklist-pr70-row-slug-match` | merge-order row for #70 + branch-slug match guard |
| #72 | `research/phase4-checklist-pr71-row-main-overlap` | merge-order row for #71 + current-main overlap docs/guards |
| #73 | `research/phase4-checklist-pr72-row-predecessor-guard` | merge-order row for #72 + per-row predecessor guard |
| #74 | `research/phase4-checklist-pr73-row-non-empty-slug-guard` | merge-order row for #73 + non-empty slug guard |
| #75 | `research/phase4-checklist-pr74-row-no-forward-refs-guard` | merge-order row for #74 + no-forward-refs guard |

New stacked PRs should append their row here so the map stays current. Every
issue the board marks "(in progress)" must be named in the "Lands" column of
some row, every issue the "Lands" column names (other than stacked PR
numbers, which the table legitimately references) must be a live in-progress
board card, each row must name a branch distinct from every other row, a
self-referential maintenance row (branch `…-prNN-row-…`) must say "merge-order
row for #NN", carry a non-empty descriptive branch slug, and describe what that
slug names; NN must be the row's own PR number minus one (each maintenance PR
appends its immediate predecessor's row), no row may reference a PR or
issue number greater than or equal to its own in its Lands cell (the table
grows in merge order, so a forward or self reference cannot exist yet), and
the dated verification notes at the top of this file must appear in
chronological (non-decreasing) order (they are the audit trail of
main-movement checks, so an out-of-order note means one was pasted into the
wrong paragraph) —
`tests/test_rebase_checklist.py` enforces all seven.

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
6. **Merge the new documentation overlaps.** Resolve `docs/PROJECT.md` as a
   semantic 3-way board merge (main's Phase 4 intro/cadence and systems cards
   + the stack's in-progress statuses and report/index links), resolve
   `CONTRIBUTING.md` by keeping both the CI-workflow sentence and this
   checklist's bullet, and take main's `README.md`/`docs/RESULTS.md` changes.
7. **Document main's new public exports.** The merged rehearsal fails
   `tests/test_api_reference.py::test_api_reference_documents_all_top_level_exports`
   until `docs/API_REFERENCE.md` covers `KDADPLRChunkwise`,
   `chunkwise_dplr_forward`, `BlockScaledFP8State`, and `stochastic_round`.
