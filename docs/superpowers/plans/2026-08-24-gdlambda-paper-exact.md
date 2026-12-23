# GD-lambda-AMG Paper-Exact Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement and verify the `n=1` specialization of Algorithm 2 from arXiv:2004.08146v2.

**Architecture:** Keep the eigensolver and DD-alphaAMG solver separated by the correction callback. Use the paper's left-Gamma5-preconditioned correction equation and a shifted chiral Galerkin stencil, while testing every projected and residual boundary numerically.

**Tech Stack:** Julia 1.11, LMP, CUDA.jl, DDalphaAMG, Test.

## Global Constraints

- Configuration 401, kappa 0.157, and GPU1 for smoke verification.
- Do not overwrite or delete any previous experiment output.
- Do not launch the full comparison before the smoke boundary checks pass.
- Preserve all unrelated dirty-worktree changes.

---

### Task 1: Exact harmonic Ritz extraction

**Files:**
- Modify: `src/GDlambdaAMG.jl`
- Test: `test/gdlambda_amg.jl`

**Interfaces:**
- Consumes: orthonormal `basis` and matching `Qbasis`.
- Produces: `harmonic_ritz(basis, Qbasis)` candidates ordered by `abs(theta)`.

- [ ] Add a dense test comparing the projected pencil and all eigenvalues with a direct generalized eigensolve.
- [ ] Run the focused test and verify the current implementation fails on a nontrivial indefinite Hermitian matrix.
- [ ] Remove target shifting and any projected-matrix transformation not present in equation (3.5).
- [ ] Run `julia --project=. test/gdlambda_amg.jl` and verify all tests pass.

### Task 2: Paper correction equation and shifted coarse operator

**Files:**
- Modify: `src/GDlambdaAMG.jl`
- Modify: `../scripts/experiments/evaluate_gdlambda_amg_learned24_vs_random24.jl`
- Test: `test/gdlambda_amg.jl`
- Test: `test/test_coarse_odd_even_schur.jl`

**Interfaces:**
- Consumes: `theta`, eigenresidual `r`, chiral coarse stencil `Dc`.
- Produces: `(D-theta*Gamma5)t=Gamma5*r` and `Dc-theta*Gamma5c`.

- [ ] Add failing tests for alternating `Gamma5c` onsite shifts and unchanged hopping blocks.
- [ ] Add a source integration test requiring `Gamma5LeftShiftedDiracOperator` and `gamma5!(shifted_rhs)`.
- [ ] Restore the left-Gamma5 correction path and shifted chiral stencil.
- [ ] Verify the shifted odd-even Schur identity and all GD tests.

### Task 3: Separate inner and coarsest stopping rules

**Files:**
- Modify: `src/DDalphaAMG.jl`
- Modify: `src/GDlambdaAMG.jl`
- Modify: `../scripts/experiments/evaluate_gdlambda_amg_learned24_vs_random24.jl`
- Test: `test/gdlambda_amg.jl`

**Interfaces:**
- Consumes: inner reduction `0.1`, inner cap `5`, coarse reduction `0.5`.
- Produces: independently counted inner and coarse iterations and true residuals.

- [ ] Add a coarse solve test whose convergence requires more than five Arnoldi steps and assert residual reduction at first threshold crossing.
- [ ] Verify it fails when `GD_COARSE_MAXITER=5` is reused from the inner cap.
- [ ] Give the coarse solver its own sufficiently large safety cap while preserving the `0.5` stopping rule.
- [ ] Verify counters and true residuals at both boundaries.

### Task 4: Algorithm 2 search-space trace

**Files:**
- Modify: `src/GDlambdaAMG.jl`
- Test: `test/gdlambda_amg.jl`

**Interfaces:**
- Consumes: 24-vector `V`, shared direction `t`, `mmin=30`, `mmax=50`.
- Produces: Algorithm 2-compatible expansion and thick-restart trace.

- [ ] Add a dense reference trace test for initial insertion, correction insertion, and a 50-to-30 thick restart.
- [ ] Run it and record the first trace mismatch.
- [ ] Change only the mismatching lifecycle operation.
- [ ] Verify basis orthogonality, retained Ritz ordering, and cached `Qbasis` consistency.

### Task 5: GPU1 boundary smoke

**Files:**
- Modify: `../scripts/experiments/evaluate_gdlambda_amg_learned24_vs_random24.jl`
- Create at runtime: `../results/experiments/gdlambda_amg_paper_exact_smoke_cfg401_gpu1_20260824/`

**Interfaces:**
- Consumes: paper-exact implementation and cfg401.
- Produces: finite summary/history/plots with verified boundary residuals.

- [ ] Confirm GPU1 is free.
- [ ] Run cfg401 with a small outer expansion cap without changing paper solver parameters.
- [ ] Verify all expected files, finite values, inner reduction/cap, coarse reduction, and GMRES4 counts.
- [ ] If any boundary fails, return to the responsible task and add a regression test before changing code.

### Task 6: Full comparison

**Files:**
- Create at runtime: a new non-overwriting result directory under `../results/experiments/`.

**Interfaces:**
- Consumes: smoke-verified solver and configurations 401 through 410.
- Produces: standard-AMG-24, raw-learned-24, and refined-learned-24 comparison tables and plots.

- [ ] Confirm no requested experiment is already running and GPU1 is free.
- [ ] Run the unchanged full paper parameter set for configurations 401 through 410.
- [ ] Verify row counts, convergence flags, residual thresholds, and plot files.
- [ ] Report results without interpreting failed runs as successful convergence.
