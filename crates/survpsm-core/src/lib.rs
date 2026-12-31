//! Right-censored survival estimation and partitioned survival economics.
mod fit;
mod math;
pub use fit::*;
pub mod economic;
pub mod reconstruct;
pub mod switching;
use math::*;
pub type Result<T> = std::result::Result<T, &'static str>;
pub const MAX: usize = 24;
#[derive(Clone, Copy, Debug)]
pub enum Link {
    Hazard,
    Odds,
    Probit,
}
#[derive(Clone, Copy, Debug)]
pub enum Family<'a> {
    Exponential,
    Weibull,
    Gompertz,
    LogNormal,
    LogLogistic,
    GeneralizedGamma,
    GeneralizedF,
    Spline(Link, &'a [f64]),
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Cure {
    None,
    Mixture,
    NonMixture,
}
#[derive(Clone, Copy, Debug)]
pub struct Model<'a> {
    pub family: Family<'a>,
    pub cure: Cure,
}
#[derive(Clone, Copy, Debug)]
pub struct Observation {
    pub time: f64,
    pub event: bool,
    pub weight: f64,
}
fn spline(x: f64, k: &[f64], p: &[D]) -> (D, D) {
    let a = k[0];
    let b = k[k.len() - 1];
    let mut y = p[0] + p[1] * c(x);
    let mut d = p[1];
    for (i, &h) in k[1..k.len() - 1].iter().enumerate() {
        let w = (b - h) / (b - a);
        // Continue the exact linear right tail without subtracting large cubes.
        if x >= b {
            let slope = -3. * (b - h) * (h - a);
            let at_b = (b - h) * ((b - h).powi(2) - (b - a).powi(2));
            y = y + p[i + 2] * c(at_b + slope * (x - b));
            d = d + p[i + 2] * c(slope);
            continue;
        }
        for (t, v) in [(h, 1.), (a, -w), (b, w - 1.)] {
            let u = (x - t).max(0.);
            let l = p[i + 2] * c(v * u * u);
            y = y + l * c(u);
            d = d + c(3.) * l
        }
    }
    (y, d)
}
fn valid_spline(k: &[f64], p: &[D]) -> bool {
    // Derivative is quadratic on each interval. Check its interior minimum too.
    k.windows(2).all(|w| {
        let f = |x| spline(x, k, p).1 .0;
        let a = f(w[0]);
        let b = f(w[1]);
        let m = f((w[0] + w[1]) / 2.);
        let q = 2. * (a + b - 2. * m);
        let l = b - a - q;
        a > 0. && b > 0. && (!(q > 0. && l < 0. && l > -2. * q) || a - l * l / (4. * q) > 0.)
    })
}
fn linked(link: Link, y: D, d: D, t: D) -> (D, D) {
    let jac = d.ln() - t;
    match link {
        Link::Hazard => (-y.exp(), jac + y - y.exp()),
        Link::Odds => (-y.sp(), jac + y - c(2.) * y.sp()),
        Link::Probit => (normal(y), jac - c(LOG_SQRT_2PI) - y * y / c(2.)),
    }
}
impl Model<'_> {
    pub fn dim(self) -> usize {
        use Family::*;
        (match self.family {
            Exponential => 1,
            GeneralizedGamma => 3,
            GeneralizedF => 4,
            Spline(_, k) => k.len(),
            _ => 2,
        }) + usize::from(self.cure != Cure::None)
    }
    fn params(self, p: &[f64], dir: usize) -> Result<[D; MAX]> {
        if p.len() != self.dim() || p.len() > MAX || p.iter().any(|x| !x.is_finite()) {
            return Err("invalid parameter vector");
        }
        let mut v = [c(0.); MAX];
        for (i, &x) in p.iter().enumerate() {
            v[i] = D(x, (i == dir) as u8 as f64)
        }
        if let Family::Spline(_, k) = self.family {
            if k.len() < 2
                || k.windows(2).any(|x| x[0] >= x[1])
                || k.iter().any(|x| !x.is_finite())
                || !valid_spline(k, &v)
            {
                return Err("invalid knots or nonmonotone spline");
            }
        }
        Ok(v)
    }
    fn eval(self, time: f64, p: &[D]) -> (D, D) {
        use Family::*;
        let t = c(time.ln());
        let one = c(1.);
        let a = p[0];
        let b = p[1];
        let scale = b.exp();
        let z = (t - a) / scale;
        let (s, f) = match self.family {
            Exponential => {
                let s = -a.exp() * c(time);
                (s, a + s)
            }
            Weibull => linked(Link::Hazard, (t - a) * scale, scale, t),
            Gompertz => {
                let u = b * c(time);
                let h = if u.0.abs() < 1e-5 {
                    one + u / c(2.) + u * u / c(6.) + u * u * u / c(24.)
                } else {
                    u.em() / u
                };
                let s = -a.exp() * c(time) * h;
                (s, a + u + s)
            }
            LogNormal => linked(Link::Probit, z, one / scale, t),
            LogLogistic => linked(Link::Odds, (t - a) * scale, scale, t),
            Spline(link, k) => {
                let (y, d) = spline(t.0, k, p);
                linked(link, y, d, t)
            }
            GeneralizedGamma => {
                let q = p[2];
                let u = q * z;
                if q.0.abs() < 0.002 && u.0.abs() < 0.03 {
                    // Signed root deviance r = sign(z) sqrt(2 (exp(u)-1-u)/q²).
                    // Expand the Jacobian in q, retaining the normal tail at r.
                    let ratio = one
                        + u * (c(1. / 3.)
                            + u * (c(1. / 12.)
                                + u * (c(1. / 60.)
                                    + u * (c(1. / 360.) + u * (c(1. / 2520.) + u / c(20160.))))));
                    let r = z * (ratio.ln() / c(2.)).exp();
                    let phi = -r * r / c(2.) - c(LOG_SQRT_2PI);
                    let tail = normal(r);
                    let adj = -q / c(3.)
                        + q * q * (r / c(12.) - q * (c(1. / 540.) + c(2. / 135.) * r * r));
                    (
                        tail + (one + (phi - tail).exp() * adj).ln(),
                        phi - q * q / c(12.) - b - t,
                    )
                } else {
                    let k = one / (q * q);
                    let x = k * u.exp();
                    (
                        gamma(k, x, q.0 > 0.),
                        (q * q).ln() / c(2.) - b - t + k * (k.ln() + u) - x - k.lg(),
                    )
                }
            }
            GeneralizedF => {
                let m = p[2].exp();
                let n = p[3].exp();
                let v = z + p[2] - p[3];
                (
                    beta(n, m, -v),
                    -b - t - m * (-v).sp() - n * v.sp() + (m + n).lg() - m.lg() - n.lg(),
                )
            }
        };
        match self.cure {
            Cure::None => (s, f),
            mode => {
                let l = p[self.dim() - 1];
                let pi = -(-l).sp();
                if mode == Cure::Mixture {
                    (pi + (s - l).sp(), f - l.sp())
                } else {
                    let h = pi * (-s.em());
                    (h, f + (-pi).ln() + h)
                }
            }
        }
    }
    pub fn survival(self, time: f64, p: &[f64]) -> Result<f64> {
        let v = self.params(p, MAX)?;
        if time == 0. {
            return Ok(1.);
        }
        if !time.is_finite() || time < 0. {
            return Err("invalid time");
        }
        let s = self.eval(time, &v).0 .0.exp();
        if (0.0..=1.).contains(&s) {
            Ok(s)
        } else {
            Err("invalid survival")
        }
    }
    pub fn score(self, data: &[Observation], p: &[f64], g: &mut [f64]) -> Result<f64> {
        if data.is_empty() || g.len() != p.len() || p.is_empty() {
            return Err("invalid dimensions");
        }
        if matches!(self.family, Family::Weibull) && self.cure == Cure::None {
            self.params(p, MAX)?;
            let k = p[1].exp();
            let (mut ll, mut a, mut b) = (0., 0., 0.);
            for o in data {
                if !(o.time > 0. && o.time.is_finite() && o.weight > 0. && o.weight.is_finite()) {
                    return Err("invalid observation");
                }
                let t = o.time.ln();
                let z = k * (t - p[0]);
                let h = z.exp();
                let d = u8::from(o.event) as f64;
                ll += o.weight * (d * (p[1] + z - t) - h);
                a += o.weight * (h - d);
                b += o.weight * (d + z * (d - h));
            }
            g[0] = k * a;
            g[1] = b;
            if !ll.is_finite() || !g.iter().all(|x| x.is_finite()) {
                return Err("nonfinite log likelihood");
            }
            return Ok(ll);
        }
        let mut value = 0.;
        for (i, gi) in g.iter_mut().enumerate() {
            let v = self.params(p, i)?;
            let mut sum = c(0.);
            let mut error = c(0.);
            for o in data {
                if !(o.time > 0. && o.time.is_finite() && o.weight > 0. && o.weight.is_finite()) {
                    return Err("invalid observation");
                }
                let (s, f) = self.eval(o.time, &v);
                let term = c(o.weight) * if o.event { f } else { s };
                let add = term - error;
                let next = sum + add;
                error = (next - sum) - add;
                sum = next;
            }
            if !sum.0.is_finite() || !sum.1.is_finite() {
                return Err("nonfinite log likelihood");
            }
            *gi = sum.1;
            value = sum.0
        }
        Ok(value)
    }
}
pub mod empirical;
pub mod inference;
pub mod input;
