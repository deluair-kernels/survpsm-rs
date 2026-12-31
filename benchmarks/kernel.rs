use std::{hint::black_box, time::Instant};
use survpsm_core::economic::*;
fn main() {
    let raw = std::fs::read(std::env::args().nth(1).unwrap()).unwrap();
    let z: Vec<_> = raw
        .as_chunks::<8>()
        .0
        .iter()
        .map(|x| f64::from_le_bytes(*x))
        .collect();
    assert_eq!(z.len(), 200000);
    let engine = ExponentialPsm::new(240, 1. / 12., 0.035, [0.82, 0.54]).unwrap();
    let l = Cholesky::new(2, &[0.16, 0.06, 0.06, 0.09]).unwrap();
    let mut rates = vec![[0.; 2]; z.len() / 2];
    let mut values = vec![0.; rates.len()];
    for _ in 0..8 {
        let start = Instant::now();
        let mut rows = rates.iter_mut();
        l.psa(&[-0.8, -1.5], black_box(&z), |p| {
            *rows.next().unwrap() = [p[0].exp(), p[1].exp()];
            Ok(())
        })
        .unwrap();
        engine.qaly_batch(&rates, &mut values).unwrap();
        let total = black_box(values.iter().sum::<f64>());
        println!("{} {:.17}", start.elapsed().as_secs_f64(), black_box(total))
    }
}
