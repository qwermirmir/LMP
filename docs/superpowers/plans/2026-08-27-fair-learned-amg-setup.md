# Fair Learned-versus-Standard AMG Setup Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make Standard and learned-refined AMG-24 differ only in their initial prototype vectors and remove the raw-learned experiment case.

**Architecture:** Refactor `setup_DDalphaAMG` so internally generated and externally supplied prototypes converge into one inverse-SAP adaptive setup loop. Simplify the experiment driver to construct two cases through that shared API.

**Tech Stack:** Julia, CUDA.jl, LMP DD-alphaAMG, Julia Test.

## Global Constraints

- Preserve all existing intentional result directories and running experiments.
- Use 24 prototypes, inverse-SAP stages 1–3, six adaptive iterations, chiral splitting, and identical solver settings for both cases.
- Do not retain the raw-learned case or a learned-only refinement loop.

---

### Task 1: Shared adaptive setup pipeline

**Files:**
- Modify: `test/ddalphaamg_setup_modes.jl`
- Modify: `src/DDalphaAMG.jl`

**Interfaces:**
- Consumes: `setup_DDalphaAMG(...; coarse_vectors, setup_mode=:inverse_sap, smoother=:vcycle, ...)`
- Produces: caller-supplied prototypes processed by the same initial smoothing and `nvcycle` adaptive loop as random prototypes.

- [ ] Add a failing regression test that records adaptive updates for external inverse-SAP prototypes.
- [ ] Run the focused test and confirm it fails because the external path skips `nvcycle`.
- [ ] Refactor prototype initialization separately from the shared smoothing/adaptive loop.
- [ ] Run setup-mode and related CPU tests.

### Task 2: Two-case experiment driver

**Files:**
- Modify: `test/gdlambda_amg.jl`
- Modify: `/home/choi/LMP/scripts/experiments/evaluate_gdlambda_amg_learned24_vs_random24.jl`

**Interfaces:**
- Consumes: shared `setup_DDalphaAMG` external-prototype path.
- Produces: `standard_amg_24` and `learned_refined_amg_24` rows only.

- [ ] Add failing source/integration assertions for two cases and absence of the old refinement loop.
- [ ] Run the focused test and observe failure.
- [ ] Replace raw/refined setup code with one learned call to the shared adaptive setup pipeline.
- [ ] Update row-count, plot legend, timing, and settings output.
- [ ] Run GD-lambdaAMG tests and syntax checks.

### Task 3: GPU smoke and handoff

**Files:**
- Create through execution: a fresh result directory under `/home/choi/LMP/results/experiments/`.

**Interfaces:**
- Consumes: two-case experiment driver.
- Produces: exactly two cfg401 summary rows and residual history.

- [ ] Run cfg401 with one expansion on a free GPU.
- [ ] Verify two summary rows, finite diagnostics, coarse tolerance, and no exception.
- [ ] Run `git diff --check` and report exact result paths.

