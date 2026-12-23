# GD-λAMG verification ledger

Reference: Frommer et al., *A multigrid accelerated eigensolver for the
Hermitian Wilson-Dirac operator in lattice QCD*, arXiv:2004.08146, especially
equations (3.5), (3.7), and Algorithm 2.

This ledger records only evidence reproducible from the current source tree.
A successful experiment is not a substitute for an operator identity test.

## Verified algorithmic requirements

| Requirement | Implementation | Verification |
|---|---|---|
| Harmonic pencil `(QV)'(QV)s = θ(QV)'Vs` | `harmonic_ritz_pencil` | Independently assembled dense generalized eigenproblem, including singular and indefinite cases |
| Select the unlocked Ritz value of smallest modulus | `harmonic_ritz`, `generalized_davidson` | Dense multi-pair target and locking tests |
| Direct residual `r = Qv-θv` | `_gd_direct_ritz_candidate` | A deliberately stale cached action is rejected and replaced by a fresh `Qv` |
| Shifted correction equation `(D-θΓ5)t=Γ5r` | `Gamma5LeftShiftedDiracOperator` | Direct Wilson-field operator identity |
| Approximate correction before restart | `generalized_davidson` | Q-application/callback ordering regression test |
| Thick restart with matching `V,QV` | restart helpers | Retained-subspace projector and direct `Q*V` comparison |
| Locking and exclusion from later search spaces | `generalized_davidson` | Dense multi-lock orthogonality and overlap traces |
| Lock every already-converged candidate before another correction | `generalized_davidson` | Regression test with three initially exact modes |
| Rank loss uses independent replacement directions | `generalized_davidson` | Forced dependent-correction regression test |
| Dynamic interpolation subset is closest to the new target | `_gd_interpolation_subset` | Deterministic subset-selection test |
| Restriction, Galerkin coarse action, and shifted chiral signs | DD-αAMG integration | Independent Wilson-field and dense coarse-operator identities |
| Coarse correction followed by four-step GMRES post-smoothing | `shifted_amg_vcycle!` | Explicitly composed dense action comparison |
| Locked-pair `Q`, `Q²`, identity, norm, and orthogonality audit | `gd_eigenpair_audit` | Fresh operator applications; no eigensolver `QV` cache is reused |

## Fresh CPU evidence

Run from `/home/choi/LMP/LMP`:

```sh
julia --project=. -e 'using Test; include("test/gdlambda_amg.jl"); include("test/gdlambda_100lock_stress.jl")'
```

Result on 2026-08-28: every test set passed. The deterministic 120-dimensional
stress problem locked 100 eigenpairs through 83 thick restarts. Its largest
direct eigen-residual was `9.993564160802179e-11`, locked-vector orthogonality
error was `3.330669215598417e-16`, and largest direct/cached action mismatch was
`2.182637346770628e-15`.

## Fresh cfg401 GPU evidence

Result directory:

`/home/choi/LMP/results/experiments/gdlambda_algorithm2_audit_nev2_cfg401_gpu1_20260828`

Both cases converged with two locked eigenpairs and no cap or rank loss. Both
found the same eigenvalues, approximately `-2.2539225087e-3` and
`-3.1417818110e-3`.

| Case | Expansions | Restarts | Solve seconds | Worst direct `Q` residual | Locked orthogonality | Worst relative `Q/Q²` identity difference |
|---|---:|---:|---:|---:|---:|---:|
| Standard AMG-24 | 95 | 4 | 504.257134 | `4.917812095131857e-9` | `2.2629986591081666e-16` | `1.1382841129900391e-10` |
| Learned + identical adaptive AMG-24 | 69 | 3 | 430.180431 | `1.7314690973291177e-9` | `2.2226123430956341e-16` | `3.0803027649111755e-10` |

The identity comparison is performed on vectors whose two sides are themselves
of order `1e-9`, so these relative differences correspond to absolute
differences of order `1e-19`.

Primary result files are `summary.csv`, `history.csv`, and
`eigenpair_audit.csv` in that directory.

The outer `Q` application counts are 217 for Standard and 165 for Learned.
They exactly equal `initial block + expansion actions + direct Ritz checks`;
thick restart and locking retain paired `V/QV` combinations and add no hidden
operator refreshes. The reported full coarse residual is independently
recomputed from the original shifted coarse equation and is stored separately
from the odd-even Schur residual.
