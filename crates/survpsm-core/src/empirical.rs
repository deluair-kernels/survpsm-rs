//! Product limits and paired exponential endpoints.
use crate::{Observation, Result};

#[derive(Debug)]
pub struct Step {
    pub time: f64,
    pub risk: usize,
    pub events: usize,
    pub censored: usize,
    pub survival: f64,
    pub se: f64,
}

/// Unweighted Kaplan-Meier with Greenwood SE. Failures precede censoring at ties.
pub fn kaplan_meier(data: &[Observation]) -> Result<Vec<Step>> {
    if data.is_empty()
        || data
            .iter()
            .any(|o| o.weight != 1. || o.time <= 0. || !o.time.is_finite())
    {
        return Err("expected unweighted follow-up");
    }
    let mut rows = data.to_vec();
    rows.sort_unstable_by(|a, b| a.time.total_cmp(&b.time));
    let (mut risk, mut s, mut g) = (rows.len(), 1., 0.);
    let mut out = Vec::new();
    for group in rows.chunk_by(|a, b| a.time == b.time) {
        let d = group.iter().filter(|o| o.event).count();
        s *= 1. - d as f64 / risk as f64;
        if d < risk {
            g += d as f64 / (risk as f64 * (risk - d) as f64)
        }
        out.push(Step {
            time: group[0].time,
            risk,
            events: d,
            censored: group.len() - d,
            survival: s,
            se: s * g.sqrt(),
        });
        risk -= group.len()
    }
    Ok(out)
}

/// Matched outcomes, one pair per independent subject. Includes cross-endpoint HC0.
pub struct PairedFit {
    pub log_rates: [f64; 2],
    pub covariance: [f64; 4],
}
pub fn paired_exponential(data: &[[Observation; 2]]) -> Result<PairedFit> {
    let mut deaths = [0.; 2];
    let mut time = [0.; 2];
    for pair in data {
        for (j, o) in pair.iter().enumerate() {
            if o.weight != 1. || !o.time.is_finite() || o.time <= 0. {
                return Err("invalid paired observation");
            }
            deaths[j] += u8::from(o.event) as f64;
            time[j] += o.time
        }
    }
    let rate = [deaths[0] / time[0], deaths[1] / time[1]];
    let log_rates = rate.map(f64::ln);
    if !log_rates.iter().all(|x| x.is_finite()) {
        return Err("unidentified endpoint");
    }
    let mut covariance = [0.; 4];
    for pair in data {
        let u = |j: usize| (u8::from(pair[j].event) as f64 - rate[j] * pair[j].time) / deaths[j];
        let (a, b) = (u(0), u(1));
        covariance[0] += a * a;
        covariance[1] += a * b;
        covariance[3] += b * b;
    }
    covariance[2] = covariance[1];
    Ok(PairedFit {
        log_rates,
        covariance,
    })
}

/// Compact paired bootstrap for integer follow-up (e.g. days) and binary events.
/// Four bit fields hold the sufficient statistics. Construction checks the largest
/// possible resample so ordinary addition cannot carry into an adjacent field.
pub struct PairedBootstrap {
    table: Box<[u64; 65536]>,
    n: usize,
    bits: u32,
    event_bits: u32,
}
impl PairedBootstrap {
    pub fn new(rows: &[[u32; 4]]) -> Result<Self> {
        let n = rows.len();
        if n == 0
            || n > 65536
            || rows
                .iter()
                .any(|&[a, b, c, d]| a == 0 || c == 0 || b > 1 || d > 1)
        {
            return Err("invalid paired records");
        }
        let longest = rows.iter().map(|r| r[0].max(r[2]) as u64).max().unwrap();
        let bits = (longest * n as u64).ilog2() + 1;
        let event_bits = n.ilog2() + 1;
        if bits + event_bits > 32 {
            return Err("paired totals exceed packing capacity");
        }
        let mut table = vec![0u64; 65536];
        for (slot, &[a, b, c, d]) in table.iter_mut().zip(rows) {
            *slot = u64::from(a)
                | (u64::from(b) << bits)
                | (u64::from(c) << 32)
                | (u64::from(d) << (32 + bits))
        }
        Ok(Self {
            table: table.into_boxed_slice().try_into().unwrap(),
            n,
            bits,
            event_bits,
        })
    }

    /// Validate the entire resampling plan once, outside the repeated kernel.
    pub fn plan<'a>(&'a self, indices: &'a [u16]) -> Result<BootstrapPlan<'a>> {
        if indices.is_empty()
            || !indices.len().is_multiple_of(self.n)
            || indices.iter().any(|&x| x as usize >= self.n)
        {
            return Err("invalid bootstrap indices");
        }
        Ok(BootstrapPlan {
            data: self,
            indices,
        })
    }
}
pub struct BootstrapPlan<'a> {
    data: &'a PairedBootstrap,
    indices: &'a [u16],
}
impl BootstrapPlan<'_> {
    /// Boundary estimates of zero are allowed in event-free resamples.
    pub fn rates(&self, start: usize, out: &mut [[f64; 2]], units_per_year: f64) -> Result<()> {
        let d = self.data;
        if !units_per_year.is_finite()
            || units_per_year <= 0.
            || start
                .checked_add(out.len())
                .is_none_or(|x| x > self.indices.len() / d.n)
        {
            return Err("invalid bootstrap range");
        }
        let mask = (1 << d.bits) - 1u64;
        let event_mask = (1 << d.event_bits) - 1u64;
        for (pair, sample) in out
            .iter_mut()
            .zip(self.indices[start * d.n..].chunks_exact(d.n))
        {
            let total = sample.iter().map(|&i| d.table[i as usize]).sum::<u64>();
            let rate =
                |x: u64| units_per_year * ((x >> d.bits) & event_mask) as f64 / (x & mask) as f64;
            *pair = [rate(total), rate(total >> 32)]
        }
        Ok(())
    }
}
