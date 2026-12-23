# GD-lambda-AMG Error-Propagator Audit Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and run a boundary-by-boundary numerical audit of the shifted DD-alphaAMG error propagator.

**Architecture:** Add reusable diagnostic-return support to the matrix-free coarse GMRES without changing its solve result, then drive it from one focused GPU diagnostic script. The script uses one fixed setup and writes independent identity, residual-trajectory, and contraction tables.

**Tech Stack:** Julia 1.11, LMP, CUDA.jl, DDalphaAMG, CSV text output, Plots.jl.

## Global Constraints

- Configuration 401, kappa 0.157, GPU1.
- Preserve all existing experimental output.
- Measure before proposing another solver fix.
- Do not run the full 401--410 comparison.

---

### Task 1: Coarse GMRES residual history

**Files:**
- Modify: `src/CoarseCorrectionLoss.jl`
- Test: `test/gdlambda_amg.jl`

**Interfaces:**
- Consumes: `_coarse_gmres_matrixfree(setup, operator, rhs; ...)`
- Produces: optional `history_callback(iteration, estimate, true_residual)` keyword

- [ ] Add a failing dense-vector regression test requiring estimated and direct residual history.
- [ ] Run `julia --project=. test/gdlambda_amg.jl` and confirm the missing keyword failure.
- [ ] Add the callback while preserving the returned coarse vector and application counter semantics.
- [ ] Run the test and confirm all GD-lambda-AMG tests pass.

### Task 2: Operator-boundary diagnostic

**Files:**
- Create: `../scripts/diagnostics/audit_gdlambda_error_propagator_cfg401.jl`
- Test: `test/gdlambda_error_propagator_audit_script.jl`

**Interfaces:**
- Consumes: paper-style `setup_DDalphaAMG`, restriction, prolongation, shifted operator, coarse GMRES, and GMRES4 V-cycle.
- Produces: three CSV files and one residual-trajectory plot in a non-overwriting result directory.

- [ ] Add a source-integration test requiring all three operator identities and all output filenames.
- [ ] Run the test and confirm it fails because the script does not exist.
- [ ] Implement fixed seeded coarse and fine probes, true residual recomputation, and per-stage ratios.
- [ ] Run the source-integration and unit tests.

### Task 3: GPU1 audit run

**Files:**
- Create at runtime: `../results/experiments/gdlambda_error_propagator_audit_cfg401_gpu1_20260824/`

**Interfaces:**
- Consumes: the diagnostic script from Task 2.
- Produces: evidence identifying the first failed boundary.

- [ ] Confirm GPU1 is free with `nvidia-smi`.
- [ ] Run the diagnostic with `CUDA_VISIBLE_DEVICES=1`.
- [ ] Verify every expected output exists and contains finite values.
- [ ] Compare every measured value with the acceptance criteria and report the first failure without changing solver behavior.
