// First-order dual numbers. One direction per pass keeps continued fractions stack-only.
#[derive(Clone, Copy, Debug)]
pub struct D(pub f64, pub f64);
pub fn c(x: f64) -> D {
    D(x, 0.)
}
impl std::ops::Add for D {
    type Output = D;
    fn add(self, b: D) -> D {
        D(self.0 + b.0, self.1 + b.1)
    }
}
impl std::ops::Sub for D {
    type Output = D;
    fn sub(self, b: D) -> D {
        D(self.0 - b.0, self.1 - b.1)
    }
}
impl std::ops::Neg for D {
    type Output = D;
    fn neg(self) -> D {
        D(-self.0, -self.1)
    }
}
#[allow(clippy::suspicious_arithmetic_impl)]
impl std::ops::Mul for D {
    type Output = D;
    fn mul(self, b: D) -> D {
        D(self.0 * b.0, self.1 * b.0 + self.0 * b.1)
    }
}
impl std::ops::Div for D {
    type Output = D;
    fn div(self, b: D) -> D {
        let x = self.0 / b.0;
        D(x, (self.1 - x * b.1) / b.0)
    }
}
impl D {
    pub fn exp(self) -> D {
        let x = self.0.exp();
        D(x, x * self.1)
    }
    pub fn ln(self) -> D {
        D(self.0.ln(), self.1 / self.0)
    }
    pub fn em(self) -> D {
        D(self.0.exp_m1(), self.0.exp() * self.1)
    }
    pub fn sp(self) -> D {
        if self.0 > 0. {
            self + (-self).exp().lp()
        } else {
            self.exp().lp()
        }
    }
    fn lp(self) -> D {
        D(self.0.ln_1p(), self.1 / (1. + self.0))
    }
    pub fn comp(self) -> D {
        if self.0 < -0.7 {
            (-self.exp()).lp()
        } else {
            (-self.em()).ln()
        }
    }
    pub fn lg(self) -> D {
        let mut x = self.0;
        if x <= 0. {
            return c(f64::NAN);
        }
        let mut v = 0.;
        while x < 12. {
            v -= 1. / x;
            x += 1.;
        }
        let z = 1. / (x * x);
        v += x.ln()
            - 0.5 / x
            - z * (1. / 12. - z * (1. / 120. - z * (1. / 252. - z * (1. / 240. - z / 132.))));
        D(libm::lgamma(self.0), v * self.1)
    }
    fn safe(self) -> D {
        if self.0.abs() < 1e-100 {
            c(1e-100)
        } else {
            self
        }
    }
}
pub const LOG_SQRT_2PI: f64 = 0.9189385332046727;
pub fn normal(z: D) -> D {
    let x = z.0;
    let l = if x > 26. {
        let u = 1. / (x * x);
        -0.5 * x * x - LOG_SQRT_2PI - x.ln()
            + (-u * (1. - u * (3. - u * (15. - u * (105. - 945. * u))))).ln_1p()
    } else {
        (0.5 * libm::erfc(x / std::f64::consts::SQRT_2)).ln()
    };
    D(l, -z.1 * (-0.5 * x * x - LOG_SQRT_2PI - l).exp())
}
fn small(x: D) -> bool {
    x.0.abs() < 2e-15 && x.1.abs() < 1e-13
}
// Log regularized gamma tails, power series below the transition, Lentz above.
pub fn gamma(a: D, x: D, upper: bool) -> D {
    let front = a * x.ln() - x - a.lg();
    let one = c(1.);
    if x.0 < a.0 + 1. {
        let mut t = one / a;
        let mut s = t;
        for i in 1..20000 {
            t = t * x / (a + c(i as f64));
            s = s + t;
            if small(t / s) {
                let p = front + s.ln();
                return if upper { p.comp() } else { p };
            }
        }
    } else {
        let mut b = x + one - a;
        let mut d = one / b;
        let mut u = c(1e100);
        let mut h = d;
        for i in 1..20000 {
            let n = c(i as f64);
            let k = n * (a - n);
            b = b + c(2.);
            d = one / (k * d + b).safe();
            u = (b + k / u).safe();
            let r = d * u;
            h = h * r;
            if small(r - one) {
                let q = front + h.ln();
                return if upper { q } else { q.comp() };
            }
        }
    }
    c(f64::NAN)
}
// I_sigmoid(v)(a,b), using symmetry to evaluate the smaller argument.
pub fn beta(a: D, b: D, v: D) -> D {
    let one = c(1.);
    let flip = v.0 > ((a.0 + 1.) / (b.0 + 1.)).ln();
    let (a, b, v) = if flip { (b, a, -v) } else { (a, b, v) };
    let x = (-(-v).sp()).exp();
    let ab = a + b;
    let front = ab.lg() - a.lg() - b.lg() - a * (-v).sp() - b * v.sp() - a.ln();
    let mut d = one / (one - ab * x / (a + one)).safe();
    let mut u = one;
    let mut h = d;
    for i in 1..10000 {
        let m = c(i as f64);
        let k = a + m + m;
        for (j, t) in [
            m * (b - m) * x / ((k - one) * k),
            -(a + m) * (ab + m) * x / (k * (k + one)),
        ]
        .into_iter()
        .enumerate()
        {
            d = one / (one + t * d).safe();
            u = (one + t / u).safe();
            let r = d * u;
            h = h * r;
            if j == 1 && small(r - one) {
                let l = front + h.ln();
                return if flip { l.comp() } else { l };
            }
        }
    }
    c(f64::NAN)
}
