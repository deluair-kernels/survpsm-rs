use super::*;
#[derive(Debug, Clone)]
pub struct Fit {
    pub coefficients: Vec<f64>,
    pub log_likelihood: f64,
    pub iterations: usize,
    pub converged: bool,
    pub max_score: f64,
    /// Row-major inverse negative Hessian approximation from BFGS.
    pub inverse_information: Vec<f64>,
}
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
pub(crate) fn maximize(
    start: &[f64],
    objective: impl Fn(&[f64], &mut [f64]) -> Result<f64>,
) -> Result<Fit> {
    let n = start.len();
    if n == 0 || n > MAX {
        return Err("invalid dimension");
    }
    let mut x = start.to_vec();
    let mut g = vec![0.; n];
    let mut h = vec![0.; n * n];
    for i in 0..n {
        h[i * n + i] = 1.
    }
    let mut f = objective(&x, &mut g)?;
    let (mut d, mut trial, mut gn, mut y, mut hy) =
        ([0.; MAX], [0.; MAX], [0.; MAX], [0.; MAX], [0.; MAX]);
    let mut it = 0;
    let norm = |g: &[f64]| g.iter().fold(0_f64, |s, x| s.max(x.abs()));
    while it < 500 && norm(&g) > 1e-6 {
        it += 1;
        for i in 0..n {
            d[i] = dot(&h[i * n..(i + 1) * n], &g)
        }
        let slope = dot(&g, &d);
        if slope <= 0. || !slope.is_finite() {
            break;
        }
        let mut step = 1. / norm(&d).max(1.);
        let mut accepted = false;
        for _ in 0..60 {
            for i in 0..n {
                trial[i] = x[i] + step * d[i]
            }
            if let Ok(v) = objective(&trial[..n], &mut gn[..n]) {
                if v.is_finite()
                    && v >= f + 1e-4 * step * slope
                    && gn[..n].iter().all(|v| v.is_finite())
                {
                    accepted = true;
                    f = v;
                    break;
                }
            }
            step *= 0.5;
        }
        if !accepted {
            break;
        }
        for i in 0..n {
            d[i] *= step;
            y[i] = g[i] - gn[i];
            g[i] = gn[i];
            x[i] = trial[i]
        }
        let sy = dot(&d, &y);
        if sy > 1e-16 {
            for i in 0..n {
                hy[i] = dot(&h[i * n..(i + 1) * n], &y)
            }
            let k = 1. + dot(&y, &hy) / sy;
            for i in 0..n {
                for j in 0..n {
                    h[i * n + j] += ((k * d[i] - hy[i]) * d[j] - d[i] * hy[j]) / sy
                }
            }
        } else if step * slope < 1e-14 {
            break;
        }
    }
    Ok(Fit {
        coefficients: x,
        log_likelihood: f,
        iterations: it,
        converged: norm(&g) <= 1e-5,
        max_score: norm(&g),
        inverse_information: h,
    })
}
impl Model<'_> {
    pub fn fit_from(self, data: &[Observation], starts: &[Vec<f64>]) -> Result<Fit> {
        if !data.iter().any(|o| o.event) {
            return Err("no failures");
        }
        starts
            .iter()
            .filter_map(|x| maximize(x, |p, g| self.score(data, p, g)).ok())
            .max_by(|a, b| a.log_likelihood.total_cmp(&b.log_likelihood))
            .ok_or("no valid start")
    }
    pub fn fit(self, data: &[Observation], starts: usize) -> Result<Fit> {
        use Family::*;
        let n = self.dim();
        if n == 0 || n > MAX || starts == 0 || data.is_empty() {
            return Err("invalid fit request");
        }
        let w: f64 = data.iter().map(|o| o.weight).sum();
        let mean = data.iter().map(|o| o.weight * o.time.ln()).sum::<f64>() / w;
        let sd = (data
            .iter()
            .map(|o| o.weight * (o.time.ln() - mean).powi(2))
            .sum::<f64>()
            / w)
            .sqrt()
            .max(0.1);
        let rate = data
            .iter()
            .filter(|o| o.event)
            .map(|o| o.weight)
            .sum::<f64>()
            / data.iter().map(|o| o.weight * o.time).sum::<f64>();
        let initial: Vec<_> = (0..starts)
            .map(|i| {
                let mut p = vec![0.; n];
                let offset = if i == 0 {
                    0.
                } else {
                    ((i as f64 * 0.61803398875).fract() - 0.5) * 2.
                };
                p[0] = mean + sd * offset;
                match self.family {
                    Exponential | Gompertz => p[0] = rate.ln() + offset,
                    Weibull | LogLogistic => p[1] = -sd.ln() + offset,
                    LogNormal | GeneralizedGamma | GeneralizedF => {
                        p[1] = sd.ln() + offset;
                        if n >= 3 {
                            p[2] = offset
                        }
                        if matches!(self.family, GeneralizedF) {
                            p[3] = -offset
                        }
                    }
                    Spline(_, k) => {
                        if k.len() >= 2 {
                            p[1] = offset.exp() / sd;
                            p[0] = -mean * p[1] + offset
                        }
                    }
                }
                if self.cure != Cure::None {
                    p[n - 1] = -1. + 2. * offset
                }
                p
            })
            .collect();
        self.fit_from(data, &initial)
    }
}
impl Model<'_> {
    /// Invert observed information from central differences of analytic scores.
    /// This is model-based covariance, unsuitable for sandwich or clustered inference.
    pub fn covariance(self, data: &[Observation], p: &[f64]) -> Result<Vec<f64>> {
        let n = p.len();
        self.params(p, MAX)?;
        let mut info = vec![0.; n * n];
        let mut plus = [0.; MAX];
        let mut minus = [0.; MAX];
        let mut x = p.to_vec();
        for j in 0..n {
            let h = f64::EPSILON.cbrt() * (1. + p[j].abs());
            x[j] = p[j] + h;
            self.score(data, &x, &mut plus[..n])?;
            x[j] = p[j] - h;
            self.score(data, &x, &mut minus[..n])?;
            x[j] = p[j];
            for i in 0..n {
                info[i * n + j] = (minus[i] - plus[i]) / (2. * h)
            }
        }
        for i in 0..n {
            for j in 0..i {
                let avg = 0.5 * (info[i * n + j] + info[j * n + i]);
                info[i * n + j] = avg;
                info[j * n + i] = avg
            }
        }
        economic::Cholesky::new(n, &info)?.inverse()
    }
}
