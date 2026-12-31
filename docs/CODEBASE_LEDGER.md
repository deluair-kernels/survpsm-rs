# Codebase ledger

Paths below are relative to `crates/survpsm-core/src` unless specified.

| File | Responsibility | Verified properties |
|---|---|---|
| lib.rs, math.rs | Log survival and density, dual arithmetic, incomplete gamma and beta tails, spline bases, cure transforms | Central differences across 39 family/link/shape and cure combinations, nested distribution identities, monotone spline guard |
| fit.rs | Deterministic starts, BFGS, score-based covariance | Exponential MLE and inverse information, interior generalized F fit, quadrature and cure parameter recovery |
| reconstruct.rs | KM inversion on half-open intervals with iterative censor correction and integer fallback | Baseline sample size, intermediate risk and event counts, incompatible anchors |
| switching.rs | Tied log-rank g-estimation, pooled logistic IPCW, secondary-baseline AFT | Known time ratio, cumulative weights, weighted product limit |
| economic.rs | Age-specific floors, waning, terminal bands, nested partitions, Cholesky PSA and batched exponential integration | Pointwise crossing correction, unit mass, nonnegative occupancy, discount parity, birthday interpolation, covariance rejection, batch remainder |
| crates/survpsm-cli/src/main.rs | Numeric CSV fitting, survival and fixed-scenario QALYs | Distribution CLI checked independently against SciPy |
| benchmarks/ | In-process Rust, C and NumPy timings | Exact aggregate equality across the three implementations and repeatability within each implementation |

## Release receipt

`scripts/verify.sh` exited 0 on the host recorded in [results.json](../benchmarks/results.json). Formatting and Clippy passed. All 14 release integration tests in [validation.rs](../crates/survpsm-core/tests/validation.rs) passed. SciPy checked 70 survival probabilities at relative tolerance 1e−10 and absolute tolerance 1e−13. The seeded 100,000-draw PSA returned the same raw sum in all languages, or 273992165429 micro-QALYs after rounding. The script rejects hosted workflow files and regenerates timings on each run.

These checks establish implementation identities on the tested inputs. They do not establish equivalence to complete R or Stata analyses. The lognormal quadrature case exercises a limiting generalized F fit without requiring interior convergence. A separate F(2,2) quadrature case requires convergence and positive-definite covariance.
