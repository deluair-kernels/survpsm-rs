//! Guyot-style inversion on half-open intervals between reported risk counts.
use crate::{Observation, Result};
/// Include the study end as the final risk anchor. End survivors are censored there.
pub fn guyot(km: &[(f64, f64)], risk: &[(f64, usize)]) -> Result<Vec<Observation>> {
    if risk.len() < 2
        || risk[0].0 != 0.
        || risk[0].1 == 0
        || risk.iter().any(|x| !x.0.is_finite())
        || risk.windows(2).any(|w| w[0].0 >= w[1].0 || w[0].1 < w[1].1)
        || km.is_empty()
        || km[0] != (0., 1.)
        || km.windows(2).any(|w| w[0].0 > w[1].0 || w[0].1 < w[1].1)
        || km.iter().any(|&(t, s)| {
            !t.is_finite()
                || t >= risk.last().unwrap().0
                || !(0.0..=1.).contains(&s)
                || t == 0. && s != 1.
        })
    {
        return Err("invalid KM or risk anchors");
    }
    let mut out = Vec::with_capacity(risk[0].1);
    let mut surv = 1.;
    let mut index = 0;
    for pair in risk.windows(2) {
        let (a, n) = pair[0];
        let (b, target) = pair[1];
        let start = index;
        while index < km.len() && km[index].0 < b {
            index += 1
        }
        let points = &km[start..index];
        let removed = n - target;
        let simulate = |nc: usize, mut write: Option<&mut Vec<Observation>>| {
            let mut left = n;
            let mut s = surv;
            let mut cens = 0;
            let ct = |j: usize| a + (b - a) * ((j as f64 + 0.5) / nc as f64);
            for &(time, y) in points {
                while cens < nc && ct(cens) < time {
                    if left == 0 {
                        return (0, s, false);
                    }
                    left -= 1;
                    cens += 1
                }
                if left == 0 || s == 0. {
                    continue;
                }
                let d = ((left as f64) * (1. - y / s))
                    .round()
                    .clamp(0., left as f64) as usize;
                if let Some(v) = write.as_mut() {
                    v.extend(std::iter::repeat_n(
                        Observation {
                            time,
                            event: true,
                            weight: 1.,
                        },
                        d,
                    ))
                }
                s *= 1. - d as f64 / left as f64;
                left -= d;
            }
            if let Some(v) = write.as_mut() {
                for j in 0..nc {
                    v.push(Observation {
                        time: ct(j),
                        event: false,
                        weight: 1.,
                    })
                }
            }
            (left.saturating_sub(nc - cens), s, left >= nc - cens)
        };
        let y = if index == 0 { 1. } else { km[index - 1].1 };
        let mut nc = if surv > 0. {
            ((n as f64 * y / surv).round() as usize)
                .saturating_sub(target)
                .min(removed)
        } else {
            removed
        };
        let mut found = false;
        for _ in 0..32 {
            let (left, _, ok) = simulate(nc, None);
            if ok && left == target {
                found = true;
                break;
            }
            let next = if left > target {
                (nc + left - target).min(removed)
            } else {
                nc.saturating_sub((target - left).max(1))
            };
            if next == nc {
                break;
            }
            nc = next
        }
        if !found {
            nc = (0..=removed)
                .find(|&i| {
                    let (l, _, ok) = simulate(i, None);
                    ok && l == target
                })
                .ok_or("incompatible risk counts and KM drops")?
        }
        surv = simulate(nc, Some(&mut out)).1;
    }
    let &(time, n) = risk.last().unwrap();
    out.extend(std::iter::repeat_n(
        Observation {
            time,
            event: false,
            weight: 1.,
        },
        n,
    ));
    out.sort_unstable_by(|a, b| a.time.total_cmp(&b.time));
    Ok(out)
}
