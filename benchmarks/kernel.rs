// In-process driver for the two empirical uncertainty calculations.
use std::{hint::black_box, io::Write, time::Instant};
use survpsm_core::{
    economic::*,
    empirical::{paired_exponential, PairedBootstrap},
    Observation,
};

fn read<const N: usize>(name: &str) -> Vec<[u8; N]> {
    let bytes = std::fs::read(format!("target/{name}.bin")).unwrap();
    let (rows, tail) = bytes.as_chunks::<N>();
    assert!(tail.is_empty());
    rows.to_vec()
}

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let workers = args[1].parse().unwrap();
    let mode = &args[2];
    let rows: Vec<_> = read("pairs")
        .into_iter()
        .map(|r: [u8; 16]| {
            std::array::from_fn::<_, 4, _>(|i| {
                u32::from_le_bytes(r[4 * i..4 * i + 4].try_into().unwrap())
            })
        })
        .collect();
    let annual = |t: u32, d: u32| Observation {
        time: t as f64 / 365.25,
        event: d == 1,
        weight: 1.,
    };
    let paired: Vec<_> = rows
        .iter()
        .map(|&[a, b, c, d]| [annual(a, b), annual(c, d)])
        .collect();
    let fit = paired_exponential(&paired).unwrap();
    let chol = Cholesky::new(2, &fit.covariance).unwrap();
    let z: Vec<_> = read("draws").into_iter().map(f64::from_le_bytes).collect();
    let idx: Vec<_> = if mode == "bootstrap" {
        read("index").into_iter().map(u16::from_le_bytes).collect()
    } else {
        vec![]
    };
    let engine = ExponentialPsm::new(240, 1. / 12., 0.035, [0.82, 0.54]).unwrap();
    let mut out = vec![0.; z.len() / 2];
    let bootstrap = PairedBootstrap::new(&rows).unwrap();
    let plan = (!idx.is_empty()).then(|| bootstrap.plan(&idx).unwrap());
    for _ in 0..10 {
        let start = Instant::now();
        engine
            .qaly_draws(&mut out, workers, |offset, rates| {
                if let Some(plan) = &plan {
                    plan.rates(offset, rates, 365.25)?;
                } else {
                    let len = rates.len();
                    let mut next = rates.iter_mut();
                    chol.psa(&fit.log_rates, &z[2 * offset..2 * (offset + len)], |p| {
                        *next.next().unwrap() = [p[0].exp(), p[1].exp()];
                        Ok(())
                    })?;
                }
                Ok(())
            })
            .unwrap();
        black_box(&out);
        let elapsed = start.elapsed().as_secs_f64();
        println!("{:.12} {:.17}", elapsed, out.iter().sum::<f64>());
    }
    let mut file = std::io::BufWriter::new(std::fs::File::create("target/rust.bin").unwrap());
    for v in out {
        file.write_all(&v.to_le_bytes()).unwrap()
    }
    file.flush().unwrap();
}
