# GD-lambda-AMG Algorithm 2 Design

## Scope

Implement Algorithm 2 in arXiv:2004.08146v2 for the learned-24 versus
standard-AMG-24 experiment, including locking and dynamic interpolation
updates when more than one eigenpair is requested.

## Mathematical path

- Hermitian eigenoperator: `Q = Gamma5 * D`.
- Harmonic extraction: solve
  `(QV)' * (QV) * s = theta * (QV)' * V * s` without target shifting or
  altering either projected matrix.
- Select the finite real harmonic Ritz value of smallest modulus.
- Residual: `r = Q*u - theta*u`, with normalized `u`.
- Correction equation: solve `(D - theta*Gamma5)t = Gamma5*r`.
- The correction equation is right-preconditioned FGMRES. It stops after the
  initial residual is reduced by `0.1` or after five FGMRES iterations.

## DD-alphaAMG preconditioner

- Use 24 adaptive test-vector prototypes, six adaptive setup iterations, and
  spin-preserving chiral splitting for `Gamma5*P = P*Gamma5c`.
- Build the shifted Galerkin stencil `Dc - theta*Gamma5c` by changing only its
  onsite diagonal.
- Solve that shifted Galerkin coarse equation directly.  Coarse odd-even is an
  optional DD-alphaAMG implementation optimization, not a mathematical
  requirement stated by Algorithm 2; it is therefore excluded from the
  paper-conformance path unless its reconstructed original-system residual is
  independently verified.
- The coarsest solve stops when its own initial residual is reduced by `0.5`;
  the five-iteration correction-equation cap must not be reused as its cap.
- Apply exactly four post-smoothing GMRES steps to `D-theta*Gamma5`.

## Search-space lifecycle

- Start with 24 supplied vectors `V` and one shared direction `t`.
- Orthogonalize `t` against `V`, normalize it, then extract the first harmonic
  Ritz pair from the resulting 25-dimensional space.
- Every correction direction is twice orthogonalized against the current
  search space before normalization and insertion.
- At dimension 50, retain the 30 nonconverged harmonic Ritz vectors with
  smallest eigenvalue modulus, along with their corresponding `Q` images.

## Verification

- Dense tests compare the harmonic pencil, correction sign, restart basis, and
  FGMRES stopping trace with direct reference calculations.
- Coarse tests verify `Dc-theta*Gamma5c`, shifted odd-even Schur identities, and
  a coarsest residual reduction of at most `0.5`.
- A cfg401 GPU1 smoke run uses a fresh result directory and records true outer,
  inner, coarse, and post-smoother residuals. Existing results are preserved.
- A full comparison run is permitted only after all boundary checks pass.
