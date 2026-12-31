use survpsm_core::{economic::*, reconstruct::*, switching::*, Family::*, *};
fn near(x: f64, y: f64, tol: f64) {
    assert!((x - y).abs() < tol * (1. + y.abs()), "{x} vs {y}")
}
fn obs(time: f64, event: bool) -> Observation {
    Observation {
        time,
        event,
        weight: 1.,
    }
}
fn model(family: Family) -> Model {
    Model {
        family,
        cure: Cure::None,
    }
}
#[test]
fn scores_match_central_differences() {
    let k = [-2., -0.3, 0.4, 2.];
    let data = [
        obs(0.12, true),
        obs(0.33, false),
        obs(1., true),
        obs(1.4, false),
        obs(3., true),
        Observation {
            time: 5.,
            event: false,
            weight: 0.6,
        },
    ];
    for (family, params) in [
        (Exponential, vec![-1.]),
        (Weibull, vec![0.1, 0.3]),
        (Gompertz, vec![-1., 0.]),
        (Gompertz, vec![-1., -0.2]),
        (LogNormal, vec![0., 0.2]),
        (LogLogistic, vec![0., 0.2]),
        (GeneralizedGamma, vec![0., 0.2, 0.]),
        (GeneralizedGamma, vec![0., 0.2, -0.5]),
        (GeneralizedGamma, vec![0., 0.2, 0.75]),
        (GeneralizedF, vec![0., 0.2, -0.3, 0.4]),
        (Spline(Link::Hazard, &k), vec![0., 1., 0.02, -0.01]),
        (Spline(Link::Odds, &k), vec![0., 1., 0.02, -0.01]),
        (Spline(Link::Probit, &k), vec![0., 1., 0.02, -0.01]),
    ] {
        for cure in [Cure::None, Cure::Mixture, Cure::NonMixture] {
            let m = Model { family, cure };
            let mut p = params.clone();
            if cure != Cure::None {
                p.push(-1.)
            }
            let mut g = vec![0.; p.len()];
            m.score(&data, &p, &mut g).unwrap();
            let mut scratch = g.clone();
            for (i, &v) in g.iter().enumerate() {
                let h = 1e-5;
                p[i] += h;
                let a = m.score(&data, &p, &mut scratch).unwrap();
                p[i] -= 2. * h;
                let b = m.score(&data, &p, &mut scratch).unwrap();
                p[i] += h;
                near(v, (a - b) / (2. * h), 1e-6)
            }
        }
    }
}
#[test]
fn exponential_mle() {
    let data = [obs(1., true), obs(2., false), obs(3., true)];
    let f = model(Exponential).fit(&data, 4).unwrap();
    assert!(f.converged);
    near(f.coefficients[0].exp(), 1. / 3., 1e-7);
    assert!(model(Exponential).fit(&[obs(1., false)], 1).is_err());
}
#[test]
fn nested_distributions() {
    for t in [0.01, 0.4, 1., 2., 20.] {
        for (fam, p) in [
            (GeneralizedGamma, vec![0., 0., 1.]),
            (Weibull, vec![0., 0.]),
            (Gompertz, vec![0., 0.]),
            (Spline(Link::Hazard, &[-1., 1.]), vec![0., 1.]),
        ] {
            near(model(fam).survival(t, &p).unwrap(), (-t).exp(), 1e-12)
        }
        near(
            model(GeneralizedF).survival(t, &[0.; 4]).unwrap(),
            1. / (1. + t),
            1e-12,
        );
        for cure in [Cure::Mixture, Cure::NonMixture] {
            near(
                Model {
                    family: Exponential,
                    cure,
                }
                .survival(100., &[0., 0.])
                .unwrap(),
                0.5,
                1e-12,
            )
        }
    }
    assert!(model(Spline(Link::Odds, &[-1., 0., 1.]))
        .survival(1., &[0., 1., 3.])
        .is_err());
}
#[test]
fn km_risk_and_events() {
    let ipd = guyot(
        &[(0., 1.), (1., 0.8), (4., 0.6)],
        &[(0., 10), (3., 6), (6., 4)],
    )
    .unwrap();
    assert_eq!(ipd.len(), 10);
    assert_eq!(ipd.iter().filter(|r| r.time >= 3.).count(), 6);
    assert_eq!(ipd.iter().filter(|r| r.event).count(), 3);
    assert!(guyot(&[(0., 1.), (2., 0.)], &[(0., 10), (3., 9)]).is_err());
}
#[test]
fn switching_estimators() {
    let rows: Vec<_> = [1., 2., 3., 4.]
        .into_iter()
        .flat_map(|t| {
            [false, true].map(|a| Subject {
                treated_arm: a,
                time: if a { 2. * t } else { t },
                exposed: if a { 2. * t } else { 0. },
                event: true,
                administrative_end: 20.,
            })
        })
        .collect();
    near(rpsftm(&rows, -2., 0., true).unwrap(), -2_f64.ln(), 1e-9);
    let stages: Vec<_> = rows
        .iter()
        .map(|r| Stage {
            baseline: 1.,
            post: r.time,
            event: true,
            switched: r.treated_arm,
            controls: &[],
        })
        .collect();
    let (fit, adj) = two_stage(&stages).unwrap();
    assert!(fit.converged);
    near(fit.coefficients[1], 2_f64.ln(), 1e-6);
    near(adj[0].time, adj[1].time, 1e-6);
    let history: Vec<_> = [(0, false), (0, false), (1, true), (2, true)]
        .map(|(id, switched)| Period {
            id,
            switched,
            covariates: &[1.],
        })
        .into();
    let (_, w) = ipcw(&history, 10.).unwrap();
    assert_eq!(w, vec![2., 4., 0., 0.]);
}
fn scenario() -> Scenario<'static> {
    Scenario {
        cycles: 2,
        step: 1.,
        cost_discount: 0.,
        health_discount: 0.,
        mortality: &[],
        waning: None,
        terminal: &[],
    }
}
#[test]
fn crossing_is_pointwise() {
    let mut e = Engine::new(3, scenario()).unwrap();
    let out = e
        .run(&[1.; 3], &[1.; 3], |j, t| {
            ([[0.9, 0.8, 0.85], [0.4, 0.5, 0.7]][t as usize - 1][j], 1.)
        })
        .unwrap();
    near(e.occupancy[4], 0.8, 1e-14);
    near(e.occupancy[8], 0.4, 1e-14);
    for row in e.occupancy.chunks(4) {
        assert!(row.iter().all(|x| *x >= 0.));
        near(row.iter().sum(), 1., 1e-14)
    }
    near(out.life_years, 1.7, 1e-14);
    near(out.qaly, out.cost, 1e-14)
}
#[test]
fn floors_waning_terminal() {
    let s = Scenario {
        mortality: &[0.1, 0.1, 0.1],
        waning: Some((1., 1.)),
        terminal: &[(1, -0.5)],
        ..scenario()
    };
    let mut e = Engine::new(1, s).unwrap();
    let out = e.run(&[0.], &[1.], |_, t| (1., (-0.2 * t).exp())).unwrap();
    let a = (-0.1_f64).exp();
    let b = (-0.3_f64).exp();
    let c = (-0.5_f64).exp();
    near(out.life_years, 0.5 + a + 0.5 * b, 1e-14);
    near(out.qaly, out.life_years - 0.25 * (1. + a - b - c), 1e-14);
}
#[test]
fn fast_path_matches_general() {
    let mut e = Engine::new(
        2,
        Scenario {
            cycles: 240,
            step: 1. / 12.,
            health_discount: 0.035,
            ..scenario()
        },
    )
    .unwrap();
    for (x, y) in [(0.1, 0.2), (0.4, 0.1), (0., 0.)] {
        let q = e
            .run(&[0., 0.], &[0.82, 0.54], |j, t| {
                ((-t * [x, y][j]).exp(), 1.)
            })
            .unwrap()
            .qaly;
        near(
            q,
            ExponentialPsm::new(240, 1. / 12., 0.035, [0.82, 0.54])
                .unwrap()
                .qaly(x, y)
                .unwrap(),
            1e-12,
        )
    }
}
#[test]
fn correlated_draws() {
    assert!(Cholesky::new(2, &[1., 2., 2., 1.]).is_err());
    let l = Cholesky::new(2, &[4., 2., 2., 2.]).unwrap();
    l.psa(&[1., 1.], &[2., 3.], |p| {
        assert_eq!(p, &[5., 6.]);
        Ok(())
    })
    .unwrap()
}
#[test]
fn attained_age_and_batch() {
    let h = life_table(&[0.1, 0.2], 0.5, 1., 1).unwrap();
    near((-h[0]).exp(), 0.72_f64.sqrt(), 1e-14);
    let e = ExponentialPsm::new(15, 0.5, 0.03, [0.8, 0.4]).unwrap();
    let rates: Vec<_> = (0..19).map(|i| [i as f64 / 10., 0.2]).collect();
    let mut out = [0.; 19];
    e.qaly_batch(&rates, &mut out).unwrap();
    for (v, [x, y]) in out.into_iter().zip(rates) {
        assert_eq!(v, e.qaly(x, y).unwrap())
    }
}
#[test]
fn weighted_product_limit() {
    let history: Vec<_> = [
        (0, false),
        (0, false),
        (1, true),
        (2, false),
        (3, false),
        (3, true),
    ]
    .map(|(id, switched)| Period {
        id,
        switched,
        covariates: &[1.],
    })
    .into();
    let (fit, s) = ipcw_survival(&history, &[false, true, false, true, false, false], 10.).unwrap();
    assert!(fit.converged);
    near(s[0], 2. / 3., 1e-12);
    assert_eq!(s[1], 0.);
}
#[test]
fn multistart_quantile_quadrature() {
    // Gaussian-weighted grid quadrature for a standard lognormal expectation.
    let data: Vec<_> = (-40..=40)
        .map(|i| {
            let z = i as f64 / 10.;
            Observation {
                time: z.exp(),
                event: true,
                weight: (-z * z / 2.).exp(),
            }
        })
        .collect();
    for family in [
        Exponential,
        Weibull,
        Gompertz,
        LogNormal,
        LogLogistic,
        GeneralizedGamma,
        GeneralizedF,
        Spline(Link::Probit, &[-3., 0., 3.]),
    ] {
        let m = model(family);
        let fit = m.fit(&data, 3).unwrap();
        assert!(fit.log_likelihood.is_finite() && fit.max_score.is_finite());
        if !matches!(family, GeneralizedF) {
            assert!(fit.converged, "{family:?} {fit:?}")
        }
        let mut prev = 1.;
        for t in [0.1, 0.5, 1., 5., 10.] {
            let s = m.survival(t, &fit.coefficients).unwrap();
            assert!(s <= prev);
            prev = s
        }
    }
}
#[test]
fn interior_generalized_f_and_information() {
    // Log-logistic density integrated on the log-time axis, F(2,2) at unit scale.
    let data: Vec<_> = (-150..=150)
        .map(|i| {
            let time = (i as f64 / 10.).exp();
            Observation {
                time,
                event: true,
                weight: time / (1. + time).powi(2),
            }
        })
        .collect();
    let m = model(GeneralizedF);
    let f = m.fit(&data, 3).unwrap();
    assert!(f.converged, "{f:?}");
    for v in &f.coefficients {
        assert!(v.abs() < 0.01)
    }
    let covariance = m.covariance(&data, &f.coefficients).unwrap();
    assert!(Cholesky::new(4, &covariance).is_ok());
    let exp = model(Exponential);
    let rows = [obs(1., true), obs(2., false), obs(3., true)];
    near(exp.covariance(&rows, &[-3_f64.ln()]).unwrap()[0], 0.5, 1e-9)
}
#[test]
fn cure_parameters_recovered_from_expected_likelihood() {
    let pi = 0.3_f64;
    for cure in [Cure::Mixture, Cure::NonMixture] {
        let m = Model {
            family: Exponential,
            cure,
        };
        let s = |t: f64| {
            let base = (-t).exp();
            if cure == Cure::Mixture {
                pi + (1. - pi) * base
            } else {
                pi.powf(1. - base)
            }
        };
        let mut data: Vec<_> = (0..800)
            .map(|i| {
                let t = i as f64 / 100.;
                Observation {
                    time: t + 0.005,
                    event: true,
                    weight: s(t) - s(t + 0.01),
                }
            })
            .collect();
        data.push(Observation {
            time: 8.,
            event: false,
            weight: s(8.),
        });
        let f = m.fit(&data, 4).unwrap();
        assert!(f.converged);
        near(f.coefficients[0], 0., 0.0001);
        near(f.coefficients[1], (pi / (1. - pi)).ln(), 0.0001);
    }
}
