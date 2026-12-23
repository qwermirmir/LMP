# GD-lambda-AMG Error-Propagator Audit Design

## Goal

Locate the first incorrect boundary in the shifted DD-alphaAMG preconditioner independently of Davidson initial-vector quality.

## Scope

Use configuration 401 at kappa 0.157, 24 AMG prototypes, chiral splitting, six adaptive setup iterations, SAP setup stages 1/2/3 with block-MR4, shift values taken from a fixed standard-AMG harmonic Ritz extraction, and GPU1. Do not run the full eigensolver comparison.

## Measurements

The audit measures:

1. Prolongation isometry: `P'P`.
2. Spin preservation: `gamma5(Pz) = P gamma5c(z)`.
3. Shifted coarse operator identity: `Ac*z = P'*(D-theta*gamma5)*P*z`.
4. Coarse GMRES estimated and independently recomputed true residual at every iteration.
5. Fine residual after coarse correction.
6. Fine residual after GMRES4 post-smoothing.
7. Error and residual contraction for fixed random, standard-AMG, and learned directions.

## Outputs

Write a new result directory containing `operator_identities.csv`, `coarse_gmres_history.csv`, `error_propagation.csv`, `diagnostic.log`, and `residual_trajectory.png`. Never overwrite an existing result.

## Acceptance Criteria

- Algebraic identity relative errors are at most `1e-10`.
- Coarse true relative residual reaches at most `0.5`.
- Estimated and true coarse residuals agree to relative error at most `1e-8`.
- A complete V-cycle has residual ratio below `1` for each reported direction.

Any failed criterion is reported as evidence, not automatically corrected.
