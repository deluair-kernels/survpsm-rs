//! Time in years. Cumulative curves run from the innermost state to overall survival.
use crate::{Result, MAX};
#[derive(Clone, Copy, Debug, Default)]
pub struct Outcome {
    pub life_years: f64,
    pub cost: f64,
    pub qaly: f64,
}
#[derive(Clone, Copy)]
pub struct Scenario<'a> {
    pub step: f64,
    pub cycles: usize,
    pub cost_discount: f64,
    pub health_discount: f64,
    /// Annual all-cause hazards for successive cycles, empty disables flooring.
    pub mortality: &'a [f64],
    /// Linear interpolation of interval hazards to comparator hazards between these times.
    pub waning: Option<(f64, f64)>,
    /// Increasing upper bounds in cycles and additive utility adjustments.
    pub terminal: &'a [(usize, f64)],
}
pub struct Engine {
    pub occupancy: Vec<f64>,
    surv: Vec<f64>,
    cost_df: Vec<f64>,
    health_df: Vec<f64>,
    floor: Vec<f64>,
    retain: Vec<f64>,
    terminal: Vec<(usize, f64)>,
    n: usize,
    cycles: usize,
    step: f64,
    waning: bool,
}
impl Engine {
    pub fn new(n: usize, s: Scenario) -> Result<Self> {
        let cycles = s.cycles;
        let step = s.step;
        let len = cycles
            .checked_add(s.terminal.last().map_or(0, |x| x.0))
            .and_then(|x| x.checked_add(1))
            .ok_or("grid overflow")?;
        if n == 0
            || n > MAX
            || cycles == 0
            || !(step > 0. && step.is_finite())
            || len.checked_mul(n + 1).is_none()
            || [s.cost_discount, s.health_discount]
                .iter()
                .any(|x| !x.is_finite() || *x <= -1.)
            || (!s.mortality.is_empty() && s.mortality.len() < len - 1)
            || s.mortality.iter().any(|x| *x < 0. || !x.is_finite())
            || s.terminal.iter().any(|x| x.0 == 0 || !x.1.is_finite())
            || s.terminal.windows(2).any(|w| w[0].0 >= w[1].0)
            || s.waning
                .is_some_and(|(a, b)| !(a >= 0. && b >= a && b.is_finite()))
        {
            return Err("invalid scenario");
        }
        let df = |r: f64| {
            (0..=cycles)
                .map(|i| {
                    step * if i == 0 || i == cycles { 0.5 } else { 1. }
                        * (1. + r).powf(-(i as f64) * step)
                })
                .collect()
        };
        let floor = (0..len - 1)
            .map(|i| (-s.mortality.get(i).copied().unwrap_or(0.) * step).exp())
            .collect();
        let retain = (0..len - 1)
            .map(|i| {
                s.waning.map_or(1., |(a, b)| {
                    let t = (i as f64 + 0.5) * step;
                    if t <= a {
                        1.
                    } else if t >= b {
                        0.
                    } else {
                        (b - t) / (b - a)
                    }
                })
            })
            .collect();
        Ok(Self {
            occupancy: vec![0.; (cycles + 1) * (n + 1)],
            surv: vec![1.; len * n],
            cost_df: df(s.cost_discount),
            health_df: df(s.health_discount),
            floor,
            retain,
            terminal: s.terminal.to_vec(),
            n,
            cycles,
            step,
            waning: s.waning.is_some(),
        })
    }
    /// Callback returns (intervention, comparator) marginal survival at time t for curve j.
    pub fn run(
        &mut self,
        cost: &[f64],
        utility: &[f64],
        mut curve: impl FnMut(usize, f64) -> (f64, f64),
    ) -> Result<Outcome> {
        let n = self.n;
        if cost.len() != n
            || utility.len() != n
            || cost.iter().chain(utility).any(|x| !x.is_finite())
        {
            return Err("invalid rewards");
        }
        let mut prev = [1.; MAX];
        let mut base = [1.; MAX];
        for i in 1..=self.floor.len() {
            for j in 0..n {
                let (a, b) = curve(j, i as f64 * self.step);
                if !(a >= 0. && a <= prev[j]) || self.waning && !(b >= 0. && b <= base[j]) {
                    return Err("survival must be nonincreasing");
                }
                let mut r = if prev[j] == 0. { 0. } else { a / prev[j] };
                let w = self.retain[i - 1];
                if w < 1. {
                    let q = if base[j] == 0. { 0. } else { b / base[j] };
                    r = if w == 0. {
                        q
                    } else {
                        r.powf(w) * q.powf(1. - w)
                    }
                }
                prev[j] = a;
                base[j] = b;
                self.surv[i * n + j] = self.surv[(i - 1) * n + j] * r.min(self.floor[i - 1]);
            }
        }
        for i in 1..=self.floor.len() {
            for j in (1..n).rev() {
                let k = i * n + j;
                self.surv[k - 1] = self.surv[k - 1].min(self.surv[k])
            }
        }
        let mut out = Outcome::default();
        for i in 0..=self.cycles {
            let mut last = 0.;
            let mut c = 0.;
            let mut u = 0.;
            for j in 0..n {
                let s = self.surv[i * n + j];
                let p = s - last;
                self.occupancy[i * (n + 1) + j] = p;
                c += p * cost[j];
                u += p * utility[j];
                last = s
            }
            self.occupancy[i * (n + 1) + n] = 1. - last;
            out.life_years += last * self.step * if i == 0 || i == self.cycles { 0.5 } else { 1. };
            for &(k, delta) in &self.terminal {
                let next = self.surv[(i + k) * n + n - 1];
                u += (last - next) * delta;
                last = next
            }
            out.cost += c * self.cost_df[i];
            out.qaly += u * self.health_df[i];
        }
        Ok(out)
    }
}
/// Cholesky transform of row-major standard normal draws. Output is streamed to the caller.
pub struct Cholesky {
    l: Vec<f64>,
    n: usize,
}
impl Cholesky {
    pub fn new(n: usize, cov: &[f64]) -> Result<Self> {
        if n == 0 || n > MAX || cov.len() != n * n || cov.iter().any(|x| !x.is_finite()) {
            return Err("invalid covariance");
        }
        let mut l = vec![0.; n * n];
        for i in 0..n {
            for j in 0..=i {
                let mut v = cov[i * n + j];
                if (v - cov[j * n + i]).abs() > 1e-12 * (1. + v.abs()) {
                    return Err("asymmetric covariance");
                }
                for k in 0..j {
                    v -= l[i * n + k] * l[j * n + k]
                }
                l[i * n + j] = if i == j {
                    if v <= 0. || !v.is_finite() {
                        return Err("covariance not positive definite");
                    }
                    v.sqrt()
                } else {
                    v / l[j * n + j]
                }
            }
        }
        Ok(Self { l, n })
    }
    pub fn psa(
        &self,
        mean: &[f64],
        z: &[f64],
        mut consume: impl FnMut(&[f64]) -> Result<()>,
    ) -> Result<()> {
        let n = self.n;
        if mean.len() != n || z.is_empty() || !z.len().is_multiple_of(n) {
            return Err("invalid draws");
        }
        let mut p = [0.; MAX];
        for row in z.chunks_exact(n) {
            for i in 0..n {
                let mut x = mean[i];
                for (j, &v) in row[..=i].iter().enumerate() {
                    x += self.l[i * n + j] * v
                }
                if !x.is_finite() {
                    return Err("nonfinite draw");
                }
                p[i] = x
            }
            consume(&p[..n])?
        }
        Ok(())
    }
}
/// Constant-hazard three-state fast path with continuous discounting and trapezoidal integration.
pub struct ExponentialPsm {
    cycles: usize,
    step: f64,
    discount: f64,
    utility: [f64; 2],
}
impl ExponentialPsm {
    pub fn new(cycles: usize, step: f64, annual_discount: f64, utility: [f64; 2]) -> Result<Self> {
        if cycles == 0
            || !(step > 0.
                && step.is_finite()
                && annual_discount > -1.
                && annual_discount.is_finite())
            || utility.iter().any(|x| !x.is_finite())
        {
            return Err("invalid grid");
        }
        Ok(Self {
            cycles,
            step,
            discount: annual_discount.ln_1p(),
            utility,
        })
    }
    pub fn qaly(&self, pfs_rate: f64, os_rate: f64) -> Result<f64> {
        if !(pfs_rate >= 0. && os_rate >= 0. && pfs_rate.is_finite() && os_rate.is_finite()) {
            return Err("invalid rates");
        }
        let a = (-(pfs_rate.max(os_rate) + self.discount) * self.step).exp();
        let b = (-(os_rate + self.discount) * self.step).exp();
        let (mut p, mut o) = (self.utility[0] - self.utility[1], self.utility[1]);
        let mut sum = 0.5 * self.utility[0];
        for _ in 1..self.cycles {
            p *= a;
            o *= b;
            sum += p + o
        }
        p *= a;
        o *= b;
        Ok(self.step * (sum + 0.5 * (p + o)))
    }
}
impl ExponentialPsm {
    /// Eight independent scenarios per block so LLVM can vectorize across draws.
    /// Inputs are annual PFS and OS rates, one pair per output.
    pub fn qaly_batch(&self, rates: &[[f64; 2]], out: &mut [f64]) -> Result<()> {
        if rates.len() != out.len() {
            return Err("mismatched output length");
        }
        let (blocks, tail) = rates.as_chunks::<8>();
        let (results, rest) = out.as_chunks_mut::<8>();
        for (block, result) in blocks.iter().zip(results) {
            let mut a = [0.; 8];
            let mut b = [0.; 8];
            for (i, &[x, y]) in block.iter().enumerate() {
                if !(x >= 0. && y >= 0. && x.is_finite() && y.is_finite()) {
                    return Err("invalid rates");
                }
                a[i] = (-(x.max(y) + self.discount) * self.step).exp();
                b[i] = (-(y + self.discount) * self.step).exp();
            }
            let mut p = [self.utility[0] - self.utility[1]; 8];
            let mut o = [self.utility[1]; 8];
            let mut s = [0.5 * self.utility[0]; 8];
            for _ in 1..self.cycles {
                for i in 0..8 {
                    p[i] *= a[i];
                    o[i] *= b[i];
                    s[i] += p[i] + o[i]
                }
            }
            for i in 0..8 {
                p[i] *= a[i];
                o[i] *= b[i];
                result[i] = self.step * (s[i] + 0.5 * (p[i] + o[i]))
            }
        }
        for (&[x, y], v) in tail.iter().zip(rest) {
            *v = self.qaly(x, y)?
        }
        Ok(())
    }
}
/// Translate annual death probabilities indexed by integer age into interval-average
/// hazards. Piecewise constant forces of mortality allow birthdays within cycles.
pub fn life_table(qx: &[f64], age: f64, step: f64, cycles: usize) -> Result<Vec<f64>> {
    if !(age >= 0. && step > 0. && age + step * cycles as f64 <= qx.len() as f64)
        || qx.iter().any(|q| !(0.0..1.).contains(q))
    {
        return Err("invalid or incomplete life table");
    }
    let mut result = Vec::with_capacity(cycles);
    for i in 0..cycles {
        let mut t = age + step * i as f64;
        let end = age + step * (i + 1) as f64;
        if end <= t {
            return Err("time resolution too fine");
        }
        let mut h = 0.;
        while t < end {
            let j = t.floor() as usize;
            let next = end.min((j + 1) as f64);
            h -= (next - t) * (-qx[j]).ln_1p();
            t = next
        }
        result.push(h / step)
    }
    Ok(result)
}
impl Cholesky {
    pub(crate) fn inverse(&self) -> Result<Vec<f64>> {
        let n = self.n;
        let mut inverse = vec![0.; n * n];
        for j in 0..n {
            inverse[j * n + j] = 1.;
            for i in 0..n {
                let mut v = inverse[i * n + j];
                for k in 0..i {
                    v -= self.l[i * n + k] * inverse[k * n + j]
                }
                inverse[i * n + j] = v / self.l[i * n + i]
            }
            for i in (0..n).rev() {
                let mut v = inverse[i * n + j];
                for k in i + 1..n {
                    v -= self.l[k * n + i] * inverse[k * n + j]
                }
                inverse[i * n + j] = v / self.l[i * n + i]
            }
        }
        Self::new(n, &inverse)?;
        Ok(inverse)
    }
}

impl ExponentialPsm {
    /// Generate paired hazards in cache-sized chunks and integrate each draw.
    /// The generator receives the global start index and must fill the whole slice.
    pub fn qaly_draws(
        &self,
        out: &mut [f64],
        workers: usize,
        generate: impl Fn(usize, &mut [[f64; 2]]) -> Result<()> + Sync,
    ) -> Result<()> {
        if workers == 0 || out.is_empty() {
            return Err("invalid batch");
        }
        let chunk = out
            .len()
            .div_ceil(workers.min(std::thread::available_parallelism().map_or(1, usize::from)));
        let generate = &generate;
        std::thread::scope(|scope| {
            let mut tasks = Vec::new();
            for (i, values) in out.chunks_mut(chunk).enumerate() {
                tasks.push(scope.spawn(move || {
                    const BLOCK: usize = 512;
                    let mut rates = [[0.; 2]; BLOCK];
                    for (j, part) in values.chunks_mut(BLOCK).enumerate() {
                        let r = &mut rates[..part.len()];
                        generate(i * chunk + j * BLOCK, r)?;
                        self.qaly_batch(r, part)?;
                    }
                    Ok(())
                }));
            }
            for task in tasks {
                task.join().map_err(|_| "worker failed")??
            }
            Ok(())
        })
    }
}
