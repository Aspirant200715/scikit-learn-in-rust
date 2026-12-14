# Reading linear solver results

`Err` means the fit failed. Check the input dimensions, finite values,
weights and solver settings first. Sample weights must be nonnegative with
positive mass; logistic regression requires positive mass in every class.
An error can also indicate numerical overflow or a failed factorization.

An iterative fit can return `Ok` with a useful last iterate before reaching
tolerance. Check `SolverStop` rather than comparing `n_iter` to `max_iter`:
the last step can satisfy the stopping test.

| Solver | Where to look | Meaning of `Converged` |
| --- | --- | --- |
| Sparse Ridge | `Ridge::solve_lsqr` returns `(model, reports)` in target order | The augmented residual or its normal-equation residual meets the relative tolerance. |
| Logistic regression | `model.stop_reason()`, `gradient_norm`, `loss`, `n_iter` | The infinity norm of the gradient (minimum-norm subgradient for L1) is at most `tol`. Loss and gradient are divided by total weight. |
| SGD | `fit.stop_reason()`, `n_iter()`, `samples_seen()` | The epoch objective met the no-improvement rule after any adaptive rate reductions. For multiclass fits every binary solver must stop. This is a patience test, not a gradient bound. |

`IterationLimit` means tolerance was still unmet. `Stalled` means the
solver could not advance, for example when L-BFGS backtracking found no
acceptable step. Check feature scales before increasing the budget.
SGD reports `FixedEpochs` for `tol: None` and `PartialFit` for a one-batch
update. Logistic cross-validation with `refit: false` reports `Evaluated`
on the averaged model; `converged` on that model still tests its gradient.

## Ridge residuals

Dense Ridge uses direct solves. For CSR, `solve_lsqr` takes the same data,
weights and intercept choice as `solve`, followed by `tol` and `max_iter`.
Each `LsqrDiagnostics` contains the iteration count, stopping reason and
recurrence estimates of `‖r‖₂` and `‖Aᵀr‖₂`, where `r = b − Aβ`. With
`s = max(weight)` (one without weights), center `X` and `y` by their
weighted means if fitting an intercept. Multiply each row by `√(weight/s)`,
then append `√(alpha/s) I` to the design and zeros to the target. These
are `A` and `b`. A correct penalized fit can have a large residual and a
small normal-equation residual. Recompute them directly when checking an
ill-conditioned system; recurrence estimates can drift.

## Independent checks

[`tests/solver_stress.rs`](../tests/solver_stress.rs) uses a symmetric
duplicate-column Ridge solution at offset `10¹⁵ + 1`, diagonal normal
equations, a logistic optimum with probability `3/4`, softmax tails and
an SGD prediction error that halves per visit. The exact SGD update is
[`Coordinate.sgd_prediction_step`](../proofs/Coordinate.lean). These
fixtures check the mathematics independently of another solver. The
existing PyO3 benchmark worker does not accept these stress fixtures or
return per-solver stopping diagnostics.
