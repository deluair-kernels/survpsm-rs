//! Sandwich inference for independent rows, independent clusters or an ordered series.
//! HC2/3 and CRV2/3 use the score-space projection (OPG working leverage).
use crate::{Model, Observation, Result, MAX};
use nalgebra::{DMatrix, DVector};
use std::collections::BTreeMap;

#[derive(Clone, Copy)]
pub enum Variance<'a> {
    HC0,
    HC1,
    HC2,
    HC3,
    CRV1(&'a [u64]),
    CRV2(&'a [u64]),
    CRV3(&'a [u64]),
    Hac(usize),
}

pub(crate) fn full_rank(mut x: DMatrix<f64>) -> Result<()> {
    let p = x.ncols();
    if p == 0 || x.nrows() < p || p > MAX {
        return Err("invalid design dimensions");
    }
    for mut col in x.column_iter_mut() {
        let norm = col.norm();
        if !norm.is_finite() || norm == 0. {
            return Err("invalid or zero design column");
        }
        col /= norm;
    }
    if x.svd(false, false).rank(1e-10) != p {
        return Err("rank deficient design");
    }
    Ok(())
}

impl Model<'_> {
    /// Row-major sandwich covariance. Weights multiply individual scores before forming products.
    pub fn sandwich(self, data: &[Observation], p: &[f64], method: Variance) -> Result<Vec<f64>> {
        use Variance::*;
        let (n, k) = (data.len(), p.len());
        if n <= k {
            return Err("insufficient residual degrees of freedom");
        }
        let bread = DMatrix::from_row_slice(k, k, &self.covariance(data, p)?);
        let mut scores = DMatrix::zeros(n, k);
        let mut row = [0.; MAX];
        for (i, o) in data.iter().enumerate() {
            self.score(std::slice::from_ref(o), p, &mut row[..k])?;
            for j in 0..k {
                scores[(i, j)] = row[j]
            }
        }
        let mut meat = DMatrix::zeros(k, k);
        match method {
            HC0 | HC1 | Hac(_) => {
                meat = scores.tr_mul(&scores);
                if matches!(method, HC1) {
                    meat *= n as f64 / (n - k) as f64
                }
                if let Hac(lags) = method {
                    if lags >= n {
                        return Err("bandwidth must be less than sample size");
                    }
                    for lag in 1..=lags {
                        let cross = scores.rows(lag, n - lag).tr_mul(&scores.rows(0, n - lag));
                        meat += (&cross + cross.transpose()) * (1. - lag as f64 / (lags + 1) as f64)
                    }
                }
            }
            HC2 | HC3 => {
                let u = projection(scores.clone())?.0;
                for (s, h) in scores.row_iter().zip(u.row_iter()) {
                    let r = 1. - h.norm_squared();
                    if r <= 1e-12 {
                        return Err("unit leverage");
                    }
                    meat += s.tr_mul(&s) / if matches!(method, HC2) { r } else { r * r }
                }
            }
            CRV1(ids) | CRV2(ids) | CRV3(ids) => {
                if ids.len() != n {
                    return Err("cluster length mismatch");
                }
                let mut groups = BTreeMap::new();
                for (i, id) in ids.iter().enumerate() {
                    groups.entry(id).or_insert_with(Vec::new).push(i)
                }
                let count = groups.len();
                if count < 2 {
                    return Err("need at least two clusters");
                }
                if matches!(method, CRV1(_)) {
                    for indices in groups.values() {
                        let s = scores.select_rows(indices).row_sum();
                        meat += s.tr_mul(&s);
                    }
                    meat *= count as f64 / (count - 1) as f64 * (n - 1) as f64 / (n - k) as f64;
                } else {
                    // S=U B'. Move the cluster adjustment through U' so the
                    // eigendecomposition is only k by k even for large clusters.
                    let (u, b) = projection(scores)?;
                    for indices in groups.values() {
                        let block = u.select_rows(indices);
                        let e = (DMatrix::identity(k, k) - block.tr_mul(&block)).symmetric_eigen();
                        if e.eigenvalues.min() <= 1e-12 {
                            return Err("singular cluster leverage");
                        }
                        let mut v = e.eigenvectors.tr_mul(&block.row_sum().transpose());
                        for (a, d) in v.iter_mut().zip(e.eigenvalues.iter()) {
                            *a /= if matches!(method, CRV2(_)) {
                                d.sqrt()
                            } else {
                                *d
                            }
                        }
                        let s = &b * (e.eigenvectors * v);
                        meat += &s * s.transpose()
                    }
                }
            }
        }
        let v = &bread * meat * bread.transpose();
        if !v.iter().all(|x| x.is_finite()) {
            return Err("nonfinite covariance");
        }
        Ok(v.transpose().as_slice().to_vec())
    }

    /// IID pairs bootstrap. Fail closed on unidentified or unconverged replicates.
    pub fn bootstrap(
        self,
        data: &[Observation],
        draws: usize,
        starts: usize,
        mut seed: u64,
    ) -> Result<Vec<f64>> {
        if draws < 2 || data.is_empty() {
            return Err("invalid bootstrap dimensions");
        }
        let k = self.dim();
        if k == 0 || k > MAX {
            return Err("invalid model");
        }
        let mut sample = data.to_vec();
        let mut mean = DVector::zeros(k);
        let mut ss = DMatrix::zeros(k, k);
        for i in 1..=draws {
            for o in &mut sample {
                // SplitMix64 with multiply-high index mapping.
                seed = seed.wrapping_add(0x9e3779b97f4a7c15);
                let mut z = seed;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
                *o = data[(((z ^ (z >> 31)) as u128 * data.len() as u128) >> 64) as usize]
            }
            let f = self.fit(&sample, starts)?;
            if !f.converged {
                return Err("bootstrap replicate failed to converge");
            }
            let delta = DVector::from_vec(f.coefficients) - &mean;
            mean += &delta / i as f64;
            ss += (&delta * delta.transpose()) * ((i - 1) as f64 / i as f64)
        }
        Ok((ss / (draws - 1) as f64).as_slice().to_vec())
    }
}

fn projection(scores: DMatrix<f64>) -> Result<(DMatrix<f64>, DMatrix<f64>)> {
    let k = scores.ncols();
    let s = scores.svd(true, true);
    if s.rank(s.singular_values.max() * 1e-10) != k {
        return Err("rank deficient score projection");
    }
    Ok((
        s.u.unwrap(),
        s.v_t.unwrap().transpose() * DMatrix::from_diagonal(&s.singular_values),
    ))
}
