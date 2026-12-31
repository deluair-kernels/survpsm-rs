# survpsm-rs

Rust tools for extrapolating right-censored survival and integrating oncology partitioned survival models. The library covers curve reconstruction, treatment switching, likelihood fitting, economic scenarios and correlated probabilistic sensitivity analysis (PSA). The only external Rust dependency is `libm`.

## Run locally

Use stable Rust with rustfmt and Clippy. Verification also needs Bash, Clang, Python 3, NumPy and SciPy.

```sh
cargo build --release --bins
target/release/survpsm fit weibull arm.csv 8
target/release/survpsm fit mix:gg arm.csv 8
target/release/survpsm survival gf 2.5 0 0 0 0
target/release/survpsm qaly 0.45 0.22
scripts/verify.sh
```

Input is headerless numeric CSV with columns `time,event[,weight]`. Times and weights are positive. Use 1 for failure and 0 for right censoring. A nonconverged fit prints diagnostics and exits with status 2. The QALY command takes annual PFS and OS hazards, with monthly cycles over 20 years, utilities 0.82 and 0.54 and 3.5% annual discounting. Configure other scenarios through the library.

## From fitted curves to outcomes

Add `survpsm-core` as a path or Git dependency. This example takes separate progression-free and overall survival observations in years. Supply annual state costs and utilities in the same order.

```rust
use survpsm_core::{economic::*, Cure, Family, Model, Observation, Result};

fn evaluate(pfs: &[Observation], os: &[Observation],
            costs: [f64; 2], utilities: [f64; 2]) -> Result<Outcome> {
    let model = Model { family: Family::Weibull, cure: Cure::None };
    let fits = [model.fit(pfs, 8)?, model.fit(os, 8)?];
    if fits.iter().any(|f| !f.converged) { return Err("inspect fit"); }
    let mut engine = Engine::new(2, Scenario {
        step: 1.0 / 12.0, cycles: 240, cost_discount: 0.035,
        health_discount: 0.035, mortality: &[], waning: None,
        terminal: &[(3, -0.10), (6, -0.04)],
    })?;
    engine.run(&costs, &utilities, |j, t| {
        let s = model.survival(t, &fits[j].coefficients).unwrap_or(f64::NAN);
        (s, 1.0) // comparator unused when waning is disabled
    })
}
```

## Statistical conventions

The objective is Σ wᵢ [δᵢ log f(tᵢ) + (1−δᵢ) log S(tᵢ)]. Forward-mode differentiation propagates scores through series and continued fractions. Multi-start BFGS uses Armijo backtracking. Inspect the best likelihood, maximum absolute score and convergence flag. `fit_from` accepts explicit starts. `covariance` inverts the symmetrized negative derivative of the analytic score using central differences and Cholesky solves.

| CLI | Parameters in order | Definition |
|---|---|---|
| exp | log λ | S = exp(−λt) |
| weibull | log b, log k | S = exp(−(t/b)ᵏ) |
| gompertz | log λ, g | h = λ exp(gt), including g = 0 |
| lnorm | μ, log σ | log T = μ + σZ, Z standard normal |
| llogis | log b, log k | S = 1/(1+(t/b)ᵏ) |
| gg | μ, log σ, Q | Prentice generalized gamma with signed Q and lognormal limit |
| gf | μ, log σ, log a, log b | log T = μ + σ log F(2a,2b), original [generalized F](https://chjackson.github.io/flexsurv/reference/GenF.html) |

Prefix with `mix:` or `nonmix:` and append logit π for survival π+(1−π)S or π^(1−S). A negative Gompertz slope already gives positive limiting survival. Avoid interpreting π as the total long-term survivor fraction in that case.

[Royston–Parmar](https://doi.org/10.1002/sim.1203) splines use ordered log-time knots including boundaries, an intercept, a linear term and one restricted cubic term per interior knot. The predictor is log cumulative hazard, log failure odds or probit failure probability. Nonpositive slopes anywhere on the real line are rejected.

- [Guyot reconstruction](https://doi.org/10.1186/1471-2288-12-9) iterates uniform censor counts between risk anchors and rounds deaths using the last reconstructed KM level. Include (0,1), a baseline risk count and an end anchor strictly after the last curve point. Remaining patients are censored at that anchor. Digitization and censor placement introduce uncertainty.
- [Switching adjustment](https://sheffield.ac.uk/media/34229/download?attachment=) includes RPSFTM with U = T_off + exp(ψ)T_on, optional recensoring and a bracketed log-rank sign change. IPCW fits pooled logistic switch probabilities to ordered patient periods and computes capped cumulative inverse probabilities and weighted product limits. Two-stage Weibull AFT rescales post-baseline time for immediate switchers by exp(−β_switch).
- For nested curves, clamp each inner probability to the next outer one before differencing. Three-state occupancy is PFS, OS−PFS and 1−OS. The engine integrates discounted costs and QALYs by trapezoids and returns undiscounted life-years. Mortality floors use the larger of interval and population hazards. `life_table` converts age-indexed annual death probabilities. Waning interpolates intervention hazards toward comparator hazards at cycle midpoints. Terminal utility bands weight OS differences at future offsets, so include lookahead in mortality inputs.
- `Cholesky::psa` streams μ+Lz from caller-supplied row-major standard normals and a positive-definite covariance. Include cross-endpoint covariance explicitly. Reuse an engine per scenario to avoid allocation inside the draw loop.

## Measured performance

[Same-host measurements](benchmarks/results.json) on Apple M4, Rust 1.101.0, Apple Clang 21.0.0 and NumPy 1.26.4. One warmup and seven timed runs per implementation. The workload transforms 100,000 correlated log-hazard pairs, clamps crossings and integrates 240 monthly cycles. Every implementation returned **273992.1654285643** summed discounted QALYs.

| Kernel | Median | Reference time / Rust time |
|---|---:|---:|
| Rust, eight draws per block | 6.432 ms | 1.00× |
| Clang -O3, scalar draw loop | 23.205 ms | 3.61× |
| Python with vectorized NumPy | 28.396 ms | 4.41× |

Timings exclude compilation, process startup, file I/O and random generation. SciPy provides independent distribution checks. The measured difference includes loop organization. Results apply to the constant-hazard fast path only. Exact floating-point parity may depend on the host math library and instruction set.

## Scope

Version 0.1 supports arm-level fits, up to 24 parameters or living states, and nested state partitions. It has no general transition matrix, left truncation or interval censoring. Near Q = 0 the gamma tail uses a signed-deviance expansion. Extreme shapes, sparse failures and weakly identified cure fractions can cause unstable fits. Model-based covariance does not account for weighting, reconstruction or switching uncertainty. Check positivity, confounding assumptions, common treatment effects and potential multiple RPSFTM roots separately. Independent appraisal-specific validation remains necessary. See the [codebase ledger](docs/CODEBASE_LEDGER.md).

MIT licensed. All verification runs locally.
