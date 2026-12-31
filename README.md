# survpsm-rs

Rust tools for extrapolating right-censored survival and integrating oncology partitioned survival models. The library covers curve reconstruction, treatment switching, likelihood fitting, economic scenarios and correlated probabilistic sensitivity analysis (PSA). See the [codebase ledger](docs/CODEBASE_LEDGER.md) for implementation and validation details.

## Empirical example

The [colon cancer trial extract](data/MANIFEST.md) pairs recurrence and death follow-up for each participant. Disease-free survival (DFS) ends at recurrence or death. Overall survival (OS) ends at death. Each exponential hazard is the event count divided by follow-up in years. The last column projects a 20-year three-state model with monthly trapezoids, illustrative utilities of 0.82 before recurrence and 0.54 after recurrence, and 3.5% annual discounting.

Both uncertainty analyses pool the trial arms. The Cholesky PSA uses the joint sandwich covariance of two log rates, estimated from each patient's paired scores. The bootstrap resamples whole patients and refits both rates. The ranges describe sampling variation under a constant-hazard model. They exclude uncertainty about extrapolation, utilities, and discounting. Hospital costs are descriptive only. These calculations do not estimate a causal treatment effect or a cost-effectiveness ratio.

<!-- trial -->

| Trial arm | Patients | DFS events | Deaths | Annual DFS hazard | Annual OS hazard | Modeled QALYs |
|---|---:|---:|---:|---:|---:|---:|
| Obs | 315 | 190 | 168 | 0.171950 | 0.121751 | 4.6410 |
| Lev | 310 | 182 | 161 | 0.162960 | 0.117482 | 4.7763 |
| Lev+5FU | 304 | 134 | 123 | 0.099105 | 0.082154 | 6.1348 |
| All | 929 | 506 | 452 | 0.141582 | 0.106416 | 5.1494 |

The separate FY 2024 CMS extract has 2,977 hospital reports. The median reported average length of stay was 4.407 days and median total costs were USD 186,496,713.

Cholesky QALYs had a median of 5.1497 and a central 95% draw range of 4.8317 to 5.4717.

Paired bootstrap QALYs had a median of 5.1499 and a central 95% draw range of 4.8353 to 5.4751.

Pooled five-year Kaplan–Meier OS was 56.44% (Greenwood SE 0.01629, 511 at risk). The largest absolute difference across six checks against R survival 3.8.12 was 6.37e-12.

### Sensitivity to extrapolation

These fits use the same pooled OS observations in days. Spline knots are log days. The ten- and twenty-year columns extend beyond the observed follow-up. AIC measures in-sample fit with a complexity penalty and cannot validate these tails. No population mortality floor is applied in this table.

| Model | AIC | OS at 5 years | OS at 10 years | OS at 20 years |
|---|---:|---:|---:|---:|
| `exp` | 8265.45 | 58.74% | 34.50% | 11.90% |
| `weibull` | 8267.44 | 58.74% | 34.52% | 11.93% |
| `gompertz` | 8251.16 | 57.73% | 41.31% | 29.75% |
| `lnorm` | 8217.14 | 57.41% | 38.31% | 21.73% |
| `llogis` | 8236.78 | 57.01% | 36.57% | 20.04% |
| `gg` | 8212.93 | 57.27% | 40.49% | 26.22% |
| `gf` | 8192.40 | 56.20% | 43.82% | 34.16% |
| `hazard,3,6,8` | 8204.21 | 56.97% | 41.55% | 25.70% |
| `odds,3,6,8` | 8202.86 | 56.86% | 41.69% | 28.10% |
| `probit,3,6,8` | 8213.59 | 57.38% | 40.23% | 24.85% |
| `mix:weibull` | 8206.55 | 55.48% | 48.00% | 47.69% |
| `nonmix:weibull` | 8202.19 | 55.40% | 47.50% | 47.06% |

<!-- /trial -->

## Run locally

Use stable Rust with rustfmt and Clippy. Local verification needs Bash, Clang, Python 3.11+, NumPy and SciPy. The script uses `/tmp/sota-venv/bin/python` if present, otherwise `python3`. It includes base R when `Rscript` is on PATH and checks the fitted trial model with `survival` if installed. Allow memory for the bootstrap index matrix and R's temporary copies.

```sh
cargo build --release --bins
target/release/survpsm km data/colon.csv 1826.25
target/release/survpsm fit weibull data/colon.csv 8
target/release/survpsm fit hazard,3,6,8 data/colon.csv 5
target/release/survpsm survival mix:gg 2.5 0 0 0 -1
target/release/survpsm survival gf 2.5 0 0 0 0
target/release/survpsm qaly 0.45 0.22
scripts/verify.sh
```

Supply a CSV with named `time,event` and optional `weight` columns in any order, a headerless `time,event[,weight]` file, or a `.json` array such as `[{"time":1.3,"event":true},{"time":2,"event":0}]`. Extra named fields are ignored. A weight field anywhere in JSON enables weights for the entire sample. Empty fields, null, NA, NaN, N/A and a single dot are missing. The importer reports omitted records and rejects invalid nonmissing values. JSON NaN must be quoted. The KM command requires unit weights. The trial CSV uses days and its default endpoint is OS. Times and weights are positive. Use 1 for failure and 0 for right censoring. A nonconverged fit prints diagnostics and exits with status 2. The QALY command takes annual PFS and OS hazards, with monthly cycles over 20 years, utilities 0.82 and 0.54 and 3.5% annual discounting. Configure other scenarios through the library.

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

The objective is Σ wᵢ [δᵢ log f(tᵢ) + (1−δᵢ) log S(tᵢ)]. Forward-mode differentiation propagates scores through series and continued fractions. Multi-start BFGS uses Armijo backtracking. Plain exponential fits use the exact solution. Plain Weibull fits refine the BFGS solution with the scale-profiled shape score. The CLI reports AIC, BIC using the complete row count, and model-based and HC0 standard errors where estimable. Inspect the best likelihood, maximum absolute score and convergence flag. `fit_from` accepts explicit starts. `covariance` inverts the symmetrized negative derivative of the analytic score using central differences and Cholesky solves.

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

[Royston–Parmar](https://doi.org/10.1002/sim.1203) splines use ordered log-time knots including boundaries, an intercept, a linear term and one restricted cubic term per interior knot. The predictor is log cumulative hazard, log failure odds or probit failure probability. Nonpositive slopes anywhere on the real line are rejected. Use a comma-separated CLI family such as `odds,-2,0,2`, `hazard,-2,0,2` or `probit,-2,0,2`. Knots are already on the log scale.

### Inference and follow-up

- `Model::fit_windows_from` accepts explicit starts and weighted `Window` records. Each contributes the log density, log survival, or log probability of failure in (L, R], less log survival at entry. Left censoring uses entry and L equal to zero. `window_score` uses log differences and compensated summation.
- For ordinary right-censored rows, call `model.sandwich(&rows, &fit.coefficients, Variance::CRV1(&ids))` with `survpsm_core::inference::Variance`. HC0 uses individual weighted scores. HC1 scales by n/(n−p). CRV1 sums scores by cluster and scales by G/(G−1) times (n−1)/(n−p). HAC uses Bartlett weights in supplied row order with a user-selected lag count.
- HC2/3 and CRV2/3 are working-leverage corrections. With H the projection onto the score columns, premultiply a row or cluster score matrix by (I−Hgg) to power −½ or −1 before summing. These are score-space conventions for nonlinear likelihoods. They can differ from regression-specific implementations or exact delete-cluster refits. Singular leverage blocks fail explicitly.
- `model.bootstrap(&rows, draws, starts, seed)` gives the sample covariance of IID row refits and fails on an unidentified or nonconverged replicate. Use paired sampling for correlated endpoints. Sandwich inference treats weights as fixed and does not propagate first-stage estimation error.

### Reconstruction, switching and economics

- [Guyot reconstruction](https://doi.org/10.1186/1471-2288-12-9) iterates uniform censor counts between risk anchors and rounds deaths using the last reconstructed KM level. Include (0,1), a baseline risk count and an end anchor strictly after the last curve point. Remaining patients are censored at that anchor. Digitization and censor placement introduce uncertainty.
- [Switching adjustment](https://sheffield.ac.uk/media/34229/download?attachment=) includes RPSFTM with U = T_off + exp(ψ)T_on, optional recensoring and a bracketed log-rank sign change. Evaluate `rpsftm_z` over a grid to check for multiple crossings. IPCW and two-stage designs are checked with a column-normalized SVD. Aliased effects are rejected. IPCW fits pooled logistic switch probabilities to ordered patient periods and computes capped cumulative inverse probabilities and weighted product limits. Two-stage Weibull AFT rescales post-baseline time for immediate switchers by exp(−β_switch).
- For nested curves, clamp each inner probability to the next outer one before differencing. Three-state occupancy is PFS, OS−PFS and 1−OS. The engine integrates discounted costs and QALYs by trapezoids and returns undiscounted life-years. Mortality floors use the larger of interval and population hazards. `life_table` converts age-indexed annual death probabilities. Waning interpolates intervention hazards toward comparator hazards at cycle midpoints. Terminal utility bands weight OS differences at future offsets, so include lookahead in mortality inputs.
- `Cholesky::psa` streams μ+Lz from caller-supplied row-major standard normals and a positive-definite covariance. Include cross-endpoint covariance explicitly. Reuse an engine per scenario to avoid allocation inside the draw loop.

## Measured performance

[Raw runs, versions, data hashes and parity checks](benchmarks/results.json) are regenerated together with these tables by `./scripts/verify.sh`. All four engines use the same input files. Each run computes 100,000 QALYs over 240 cycles. The paired bootstrap processes 92.9 million sampled patient records per run. The separate patient-week regression test checks that splitting follow-up into 222,012 intervals preserves the Weibull likelihood and score.

<!-- timings -->

Apple M4 · macOS-27.3.1-arm64-arm-64bit · 4 native workers · 9 timed runs per engine after 1 warmup

| Workload | Engine | Median ms | Engine time / Rust | QALY sum | Absolute sum difference | Max draw difference |
|---|---|---:|---:|---:|---:|---:|
| Cholesky | Rust | 1.3362 | 1.0000× | 515002.76743904693 | 0.0 | 0.0 |
| Cholesky | Clang C | 1.6640 | 1.2453× | 515002.76743904693 | 0.0 | 4.1744385725905886e-14 |
| Cholesky | Python / NumPy | 17.6482 | 13.2073× | 515002.76743904693 | 0.0 | 4.1744385725905886e-14 |
| Cholesky | R | 32.5849 | 24.3853× | 515002.76743904693 | 0.0 | 4.1744385725905886e-14 |
| Paired bootstrap | Rust | 7.9497 | 1.0000× | 515135.41009752225 | 0.0 | 0.0 |
| Paired bootstrap | Clang C | 7.9590 | 1.0012× | 515135.41009752225 | 0.0 | 0.0 |
| Paired bootstrap | Python / NumPy | 102.4255 | 12.8841× | 515135.41009752225 | 0.0 | 0.0 |
| Paired bootstrap | R | 853.5411 | 107.3670× | 515135.41009752225 | 0.0 | 0.0 |

<!-- /timings -->

Rust and C use native CPU tuning, the same number of threads, 512-draw chunks and eight independent lanes per time loop. Both pay thread launch costs. Checked integer packing lets Rust, C and NumPy add four bootstrap totals in one word. R uses vectorized column sums. NumPy and R use one process each with BLAS threading limited to one. All engines advance discounted DFS and OS contributions monthly after clamping the inner survival curve. Timing includes transforming or resampling and integrating. It excludes startup, parsing, random generation, calibration, and checksum calculation. The driver compares every final draw and its accurately summed total to Rust at absolute tolerance 1e−10.

## Scope

The performance comparison covers exponential PSA and refits only. It does not time flexible model selection, reconstruction, switching or a full HTA appraisal. The library supports up to 24 parameters or living states and nested partitions. It has no general transition matrix or covariate regression for the arm-level distribution fits. Near Q = 0 the gamma tail uses a signed-deviance expansion. Extreme shapes, sparse failures and weakly identified cure fractions can cause unstable fits. Switching adjustment requires substantive assumptions on positivity, confounding and common treatment effects. Check these and extrapolation plausibility independently.

MIT licensed code. All verification runs locally.
