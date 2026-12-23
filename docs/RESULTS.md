# Results

Paper-style results register for the KDA educational implementation and the
delta-state-surgery research programme. Completed results are reported as
captioned tables; results for planned experiments are **pre-registered here as
captioned shell tables** and are filled in only from reproducible, checked-in
scripts with recorded seeds and data-version hashes — per the integrity rules
in `CONTRIBUTING.md` (honest negatives, pre-registered metrics, synthetic
scope). No cell of a shell table may be filled before its gating issues are
closed.

## Completed results

**Table 1. Research-programme component status** (as of 2026-12-23).

| Component | Status | Evidence | Tracking |
|---|---|---|---|
| Sequential KDA recurrence (`kda/core.py`) | Implemented, verified | 44/44 synthetic tests pass (Table 2) | merged |
| Chunkwise DPLR parallel form (`kda/chunkwise.py`) | Implemented, verified | exact parity vs sequential form, ≤1e-4, incl. ragged lengths, streaming state, gradients | merged |
| FP8 block-scaled state cache + stochastic rounding (`kda/precision.py`) | Implemented, verified | property tests: unbiasedness, one-ULP bounds, bounded round-trip error | merged |
| Multi-head attention layer (`kda/attention.py`) | Implemented, verified | integration tests: shapes, state continuity, short-conv edge cases, gradient flow | merged |
| Phase 1 recall suite + capacity curves | Not started | — | issues #4, #5, #6 (epic #1) |
| Phase 1 systems benchmarks (FLA kernels, FP8 long-horizon) | Not started | — | issues #41, #42 |
| Phase 2 state-inspection tooling | Not started | — | issues #7, #8, #9 (epic #2) |
| Phase 3 delta-state surgery | Not started | — | issues #10–#15 (epic #3) |
| Phase 4 precision-gated / uncertainty-aware variants | Not started | — | issues #26–#28, #33–#38 (epic #25) |

**Table 2. Software-verification record** (unit/integration suite; all
synthetic data, CPU-only).

| Run | Suite | Result | Environment | Record |
|---|---|---|---|---|
| 2026-11-02 | `pytest -q` | 44 passed, 0 failed, 0 skipped (8.0 s) | Python 3.11, CPU | `results.md` (automated record) |
| 2026-12-11 | `pytest tests/ -q` | 44 passed, 0 failed, 0 skipped (2.5 s) | Python 3.12, torch 2.8.0, CPU | this register (standards-programme audit run, clean-room reconstruction of `main` @ 87f08f4) |
| 2026-12-23 | `pytest tests/ -q` | 44 passed, 0 failed, 0 skipped (2.5 s) | Python 3.12, torch 2.8.0, CPU | this register (standards-programme audit run, clean-room reconstruction of `main` @ fb14e88; 13/13 suite-relevant tracked files bit-identical to committed blobs by git hash-object parity, plus `compileall` clean) |

What Table 2 establishes: the code is internally consistent — shapes, exact
sequential↔chunkwise parity, padding no-op invariants, gradient flow, and
packaging/doc consistency all hold on synthetic data. What it does **not**
establish: any scientific claim — no experiment has been run, no benchmark
reproduced, no statistical comparison made (see the null-result policy below).

## Pre-registered result tables (shells)

**Table 3. Phase 1 — associative-recall capacity curves** *(shell;
pre-registered; gated on issues #4 → #5, #6; epic #1)*.

| Architecture | #stored pairs | Recall accuracy [95% bootstrap CI] | Seeds | Data version hash |
|---|---|---|---|---|
| Additive linear attention | TBD | TBD | TBD | TBD |
| DeltaNet | TBD | TBD | TBD | TBD |
| Gated DeltaNet | TBD | TBD | TBD | TBD |
| KDA | TBD | TBD | TBD | TBD |

Exit criterion (from `docs/ROADMAP.md`): all four architectures on the same
MQAR-style suite with bootstrap confidence intervals, on identical axes.

**Table 4. Phase 1 — chunkwise DPLR systems benchmark** *(shell;
pre-registered; gated on issues #41, #42)*.

| Sequence length | Implementation | Latency [ms] | Peak memory | Max abs deviation vs reference |
|---|---|---|---|---|
| 1k / 8k / 32k / 128k | sequential / DPLR-PyTorch / FLA-Triton | TBD | TBD | TBD (fp32, fp16) |
| 32k–1M (drift) | FP8 state cache, ± stochastic rounding | — | TBD | TBD (state-norm error curve) |

Deferred until a GPU runner is available, per issue #41; FP8 drift
measurements (issue #42) additionally require the shared harness from #41.

**Table 5. Phase 2 — state readout fidelity** *(shell; pre-registered; gated
on issues #7 → #8, #9; epic #2)*.

| Probe | Metric | Value [95% bootstrap CI] | Chance level | Verdict |
|---|---|---|---|---|
| Value readout `V̂ = SᵀK` | cosine(recovered, true) | TBD | TBD | TBD |
| Key recovery (pseudoinverse/SVD) | key-recovery accuracy | TBD | TBD | TBD |
| Channel-gating logger | per-channel α statistics by fact type | TBD | — | TBD |

Gate (from `docs/ROADMAP.md`): readout fidelity significantly above chance —
or a documented negative result that gates and reshapes Phase 3.

**Table 6. Phase 3 — delta-state surgery metrics** *(shell; pre-registered in
`docs/ROADMAP.md`; gated on issues #10–#15; epic #3)*.

| Metric (pre-registered) | Definition | Result [95% bootstrap CI] | vs memory load / gate statistics | Reported even if negative |
|---|---|---|---|---|
| Post-edit recall | accuracy of edited pair after inverse-delta update | TBD | TBD | yes |
| Interference rate | recall drop on unedited pairs, stratified by key cosine similarity | TBD | TBD | yes |
| Edit locality | ‖Δoutput‖ on unrelated queries | TBD | TBD | yes |
| Readout fidelity | from Table 5, reused | TBD | TBD | yes |
| Channel-attribution fidelity | selective recall loss, targeted vs random ablation | TBD | TBD | yes |
| Erase crosstalk (variants: β=1,v=0 / forced decay) | collateral recall loss vs key similarity | TBD | TBD | yes (inconclusive allowed) |

Known pre-registered risks (from `docs/ROADMAP.md`): state entanglement;
trained KDA may not use `S` as a clean associative memory (tested first by
Table 5); channel attribution may be diffuse — each is a reportable honest
negative.

**Table 7. Phase 4 — uncertainty calibration and variant comparison** *(shell;
pre-registered; gated on epic #25 children: #26, #35, #36, #33, #37 → #28, #38;
report #34)*.

| Variant | Recall-failure prediction (AUROC / AP) | Calibration (ECE) | Overhead vs KDA | Notes |
|---|---|---|---|---|
| KDA (baseline) | TBD | TBD | 1.0× | — |
| KDA-RLS-lite (#36) | TBD | TBD | TBD | evidence-modulated β |
| Precision-gated KDA (#33) | TBD | TBD | TBD | diagonal RLS/Kalman-style |
| GDN-2 / EDA baselines (#37) | TBD | TBD | TBD | comparison points, not new contributions |
| Adaptive hybrid routing (#38) | TBD | TBD | TBD | fallback rate vs recall gain |

Claims are limited to the tested synthetic regime unless separately validated
(issue #34 acceptance criteria).

## Figures

**Figure 1. Concept schematic of the KDA recurrence and research programme.**
Source: `docs/figures/concept_figure.md`; rendering:
`docs/figures/concept_figure.svg`. No result figures exist yet; every future
figure must be generated from a checked-in config or script (issue #34
acceptance criteria) and will be inventoried here with its generator.

## Provenance and null-result policy

- Every number in a filled table must trace to a reproducible script plus a
  dataset version hash (issue #15 acceptance criteria).
- Negative, flat, and inconclusive results are reported in these tables, not
  omitted (`CONTRIBUTING.md` integrity rule 2; `docs/ROADMAP.md` risks).
- All results are synthetic-regime only; no extrapolation to production LLMs
  (`CONTRIBUTING.md` integrity rule 4).
- The automated software-verification record in the root `results.md` is
  regenerated by tooling and is not hand-edited; this register is the
  human-curated, paper-style companion.
