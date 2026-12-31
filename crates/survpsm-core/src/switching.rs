//! Treatment switching. Times must use one common unit.
use super::*;
#[derive(Clone, Copy)]
pub struct Subject {
    pub treated_arm: bool,
    pub time: f64,
    pub event: bool,
    pub exposed: f64,
    pub administrative_end: f64,
}
pub fn counterfactual(row: Subject, psi: f64, recensor: bool) -> Result<Observation> {
    let r = psi.exp();
    if !(r.is_finite()
        && r > 0.
        && row.time > 0.
        && row.administrative_end.is_finite()
        && row.administrative_end >= row.time
        && (0.0..=row.time).contains(&row.exposed))
    {
        return Err("invalid exposure history");
    }
    let t = row.time - row.exposed + r * row.exposed;
    let end = if recensor {
        row.administrative_end * r.min(1.)
    } else {
        f64::INFINITY
    };
    if !(t.min(end) > 0. && t.min(end).is_finite()) {
        return Err("invalid adjusted time");
    }
    Ok(Observation {
        time: t.min(end),
        event: row.event && t <= end,
        weight: 1.,
    })
}
/// Hypergeometric log-rank statistic, including tied event correction.
/// Evaluate across a grid to diagnose multiple roots and loss of support.
pub fn rpsftm_z(rows: &[Subject], psi: f64, recensor: bool) -> Result<f64> {
    logrank(rows, psi, recensor, &mut Vec::with_capacity(rows.len()))
}
fn logrank(
    rows: &[Subject],
    psi: f64,
    recensor: bool,
    sample: &mut Vec<(Observation, bool)>,
) -> Result<f64> {
    sample.clear();
    for &r in rows {
        sample.push((counterfactual(r, psi, recensor)?, r.treated_arm))
    }
    sample.sort_unstable_by(|a, b| a.0.time.total_cmp(&b.0.time));
    let mut risk = rows.len();
    let mut arm = rows.iter().filter(|r| r.treated_arm).count();
    let mut s = 0.;
    let mut variance = 0.;
    let mut i = 0;
    while i < rows.len() {
        let mut j = i;
        let (mut deaths, mut obs, mut leave) = (0, 0, 0);
        while j < rows.len() && sample[i].0.time == sample[j].0.time {
            let (o, a) = sample[j];
            leave += a as usize;
            if o.event {
                deaths += 1;
                obs += a as usize
            }
            j += 1
        }
        if risk > 1 {
            let p = arm as f64 / risk as f64;
            variance += deaths as f64 * p * (1. - p) * (risk - deaths) as f64 / (risk - 1) as f64
        }
        s += obs as f64 - deaths as f64 * arm as f64 / risk as f64;
        arm -= leave;
        risk -= j - i;
        i = j
    }
    if variance > 0. {
        Ok(s / variance.sqrt())
    } else {
        Err("uninformative risk sets")
    }
}
/// Bisection of the randomized-arm log-rank score with tied events.
pub fn rpsftm(rows: &[Subject], mut lo: f64, mut hi: f64, recensor: bool) -> Result<f64> {
    if lo >= hi || rows.is_empty() {
        return Err("invalid bracket");
    }
    let mut sample = Vec::with_capacity(rows.len());
    let mut score = |psi| logrank(rows, psi, recensor, &mut sample);
    let a = score(lo)?;
    let b = score(hi)?;
    if a * b > 0. || a == b {
        return Err("no identifiable sign change");
    }
    if a == 0. {
        return Ok(lo);
    }
    if b == 0. {
        return Ok(hi);
    }
    for _ in 0..60 {
        let mid = (lo + hi) / 2.;
        let s = score(mid)?;
        if s == 0. {
            return Ok(mid);
        }
        if a * s > 0. {
            lo = mid
        } else {
            hi = mid
        }
    }
    Ok((lo + hi) / 2.)
}
pub struct Period<'a> {
    pub id: u64,
    pub switched: bool,
    pub covariates: &'a [f64],
}
/// Pooled logistic switch model. Rows sorted by patient then time, including intercept column.
/// Returns cumulative weights, zero on the artificially censored switch row.
pub fn ipcw(rows: &[Period], cap: f64) -> Result<(Fit, Vec<f64>)> {
    let n = rows.first().ok_or("empty history")?.covariates.len();
    if cap.is_nan()
        || cap < 1.
        || rows
            .iter()
            .any(|r| r.covariates.len() != n || r.covariates.iter().any(|x| !x.is_finite()))
        || rows
            .windows(2)
            .any(|w| w[0].id > w[1].id || w[0].id == w[1].id && w[0].switched)
    {
        return Err("invalid period history");
    }
    if n == 0 || n > MAX || rows.iter().all(|r| r.switched == rows[0].switched) {
        return Err("unidentified switch model");
    }
    inference::full_rank(nalgebra::DMatrix::from_fn(rows.len(), n, |i, j| {
        rows[i].covariates[j]
    }))?;
    let predict =
        |p: &[f64], r: &Period| p.iter().zip(r.covariates).map(|(a, b)| a * b).sum::<f64>();
    let fit = fit::maximize(&vec![0.; n], |p, g| {
        g.fill(0.);
        let mut ll = 0.;
        for r in rows {
            let z = predict(p, r);
            let e = r.switched as u8 as f64;
            ll += e * z - c(z).sp().0;
            for (gi, x) in g.iter_mut().zip(r.covariates) {
                *gi += x * (e - 1. / (1. + (-z).exp()))
            }
        }
        Ok(ll)
    })?;
    if !fit.converged {
        return Err("switch fit did not converge");
    }
    let probabilities = rows
        .iter()
        .map(|r| 1. / (1. + (-predict(&fit.coefficients, r)).exp()));
    if probabilities
        .zip(rows)
        .all(|(p, r)| if r.switched { p > 0.5 } else { p < 0.5 })
    {
        return Err("complete separation in switch model");
    }
    let mut last = None;
    let mut w = 1.;
    let mut out = Vec::with_capacity(rows.len());
    for r in rows {
        if last != Some(r.id) {
            w = 1.;
            last = Some(r.id)
        }
        w = if r.switched {
            0.
        } else {
            (w * (1. + predict(&fit.coefficients, r).exp())).min(cap)
        };
        if !w.is_finite() {
            return Err("weight overflow");
        }
        out.push(w)
    }
    Ok((fit, out))
}
pub struct Stage<'a> {
    pub baseline: f64,
    pub post: f64,
    pub event: bool,
    pub switched: bool,
    pub controls: &'a [f64],
}
/// Weibull AFT at a secondary baseline, immediate switch, no recensoring.
pub fn two_stage(rows: &[Stage]) -> Result<(Fit, Vec<Observation>)> {
    let n = rows.first().ok_or("empty stage")?.controls.len() + 3;
    if rows.iter().any(|r| {
        r.controls.len() != n - 3
            || !(r.baseline >= 0. && r.baseline.is_finite() && r.post > 0. && r.post.is_finite())
            || r.controls.iter().any(|x| !x.is_finite())
    }) || !rows.iter().any(|r| r.switched && r.event)
        || !rows.iter().any(|r| !r.switched && r.event)
    {
        return Err("invalid stage data");
    }
    if n > MAX {
        return Err("too many stage parameters");
    }
    inference::full_rank(nalgebra::DMatrix::from_fn(
        rows.len(),
        n - 1,
        |i, j| match j {
            0 => 1.,
            1 => u8::from(rows[i].switched) as f64,
            _ => rows[i].controls[j - 2],
        },
    ))?;
    let mut init = vec![0.; n];
    init[0] = rows.iter().map(|r| r.post.ln()).sum::<f64>() / rows.len() as f64;
    let fit = fit::maximize(&init, |p, g| {
        g.fill(0.);
        let mut ll = 0.;
        let k = p[n - 1].exp();
        for r in rows {
            let a = r.switched as u8 as f64;
            let mu = p[0]
                + p[1] * a
                + r.controls
                    .iter()
                    .zip(&p[2..])
                    .map(|(x, b)| x * b)
                    .sum::<f64>();
            let t = r.post.ln();
            let z = k * (t - mu);
            let d = r.event as u8 as f64;
            let h = z.exp();
            ll += d * (p[n - 1] + z - t) - h;
            let u = k * (h - d);
            g[0] += u;
            g[1] += u * a;
            for (j, x) in r.controls.iter().enumerate() {
                g[j + 2] += x * u
            }
            g[n - 1] += d + z * (d - h)
        }
        Ok(ll)
    })?;
    if !fit.converged {
        return Err("stage fit did not converge");
    }
    let ratio = (-fit.coefficients[1]).exp();
    let adjusted: Vec<_> = rows
        .iter()
        .map(|r| Observation {
            time: r.baseline + r.post * if r.switched { ratio } else { 1. },
            event: r.event,
            weight: 1.,
        })
        .collect();
    if adjusted.iter().any(|o| !o.time.is_finite() || o.time <= 0.) {
        return Err("invalid adjusted time");
    }
    Ok((fit, adjusted))
}
/// Weighted product limit on a common discrete follow-up grid, one row per
/// at-risk period from enrollment. Switches precede end-of-period failures.
pub fn ipcw_survival(rows: &[Period], events: &[bool], cap: f64) -> Result<(Fit, Vec<f64>)> {
    if rows.len() != events.len() {
        return Err("missing period outcomes");
    }
    let (fit, weights) = ipcw(rows, cap)?;
    let mut totals: Vec<(f64, f64)> = Vec::new();
    let mut j = 0;
    for (i, r) in rows.iter().enumerate() {
        if i == 0 || rows[i - 1].id != r.id {
            j = 0
        } else if events[i - 1] {
            return Err("record after death");
        }
        if r.switched && events[i] {
            return Err("ambiguous switch and event ordering");
        }
        if j == totals.len() {
            totals.push((0., 0.))
        }
        totals[j].0 += weights[i];
        if events[i] {
            totals[j].1 += weights[i]
        }
        j += 1;
    }
    let mut s = 1.;
    let mut curve = Vec::with_capacity(totals.len());
    for (risk, deaths) in totals {
        if !risk.is_finite() || risk <= 0. {
            return Err("no weighted support");
        }
        s *= 1. - deaths / risk;
        curve.push(s)
    }
    Ok((fit, curve))
}
