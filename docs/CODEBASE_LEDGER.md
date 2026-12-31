# Codebase ledger

Core paths are relative to `crates/survpsm-core/src`. [Validation tests](../crates/survpsm-core/tests/validation.rs) cover numerical identities and [empirical tests](../crates/survpsm-core/tests/empirical.rs) cover data, inference, and edge cases.

| Path | Responsibility | Local evidence |
|---|---|---|
| input.rs | Quoted CSV, JSON objects, named or positional fields, missing-value accounting | Invalid values, duplicate headers, partial and empty samples |
| lib.rs, math.rs | Analytic scores, incomplete gamma and beta tails, exact linear spline continuation, cure transforms | Central differences across 39 combinations, nested distribution identities, monotonicity and SciPy tails |
| fit.rs | Multi-start BFGS, exact exponential fit, profiled Weibull refinement, conditional windows, observed information | Interior generalized F fit, cure recovery, interval censoring and weekly delayed-entry decomposition |
| empirical.rs | Tied Kaplan–Meier, Greenwood uncertainty, matched log-rate covariance, packed resampling | Tied censoring and extinction, invalid indices and overflow, trial outcomes checked against R and NumPy |
| inference.rs | SVD rank checks, HC0–3, CRV1–3, Bartlett HAC, IID refit covariance | Scalar formulas, singleton-cluster identities for two parameters, seed repeatability and rejected degeneracy |
| reconstruct.rs | Guyot-style KM inversion on half-open intervals | Baseline sample size, intermediate risk and event counts, incompatible anchors |
| switching.rs | Tied log-rank g-estimation and z statistic, pooled IPCW, secondary-baseline AFT | Known time ratio, cumulative weights, product limit, rank loss, separation and no overlap |
| economic.rs | Age floors, waning, time to death, partitions, Cholesky and blocked exponential integration | Unit mass, crossing correction, discount parity, birthdays, covariance rejection and threaded remainders |
| crates/survpsm-cli/src/main.rs | Fits, diagnostics, survival, KM and fixed-scenario QALYs | Twelve fitted OS specifications and projected survival order, independent R and SciPy checks |
| data/, scripts/export_colon.R | Frozen inputs and paired endpoint construction | [Manifest](../data/MANIFEST.md), dimensions and SHA-256 validation |
| benchmarks/kernel.rs, reference.c, reference.R, check.py | Native scoped threads and pthreads, vectorized R and NumPy, input generation and timing | Nine runs after warmup, finite and repeatable checksums per engine, every final draw and accurately summed total checked to absolute 1e−10 |
| benchmarks/validate.R, tables.py | External fit checks and documentation generation | R survfit and survreg comparison, tables rendered from [results.json](../benchmarks/results.json) |
| scripts/verify.sh | Local release gate | Rejects hosted workflows and tracked runner junk, runs fmt, Clippy with denied warnings, locked release tests, builds and empirical checks |

## Interpretation and limits

The original benchmark used fixed synthetic log hazards and scalar C. Both current workloads start from the same 929 paired patients. The patient-week test expands the actual follow-up into time intervals without increasing the number of independent subjects. The bootstrap uses 100,000 independent index vectors, each of length 929. Rust, Clang and NumPy check that both endpoints' totals fit in two 32-bit fields before summing. R sums columns directly. Each timing excludes calibration and file I/O. The Python driver uses math.fsum on each engine's final output vector to isolate kernel error from reduction order.

The clinical cross-check compares five-year OS, its Greenwood standard error, number at risk, Weibull log scale, log shape and maximized log likelihood. R uses the reciprocal Weibull shape as the survreg scale. The two parameterizations are converted before comparison. The remaining extrapolations check numerical convergence and survival order. These checks provide no external evidence for the model tails, cure fractions, causal assumptions, or utilities.
