use survpsm_core::{economic::*, empirical::*, inference::Variance::*, switching::*, *};

fn model(family: Family) -> Model {
    Model {
        family,
        cure: Cure::None,
    }
}
fn trial() -> Vec<Observation> {
    input::read(concat!(env!("CARGO_MANIFEST_DIR"), "/../../data/colon.csv"))
        .unwrap()
        .rows
}
fn row(time: f64, event: bool) -> Observation {
    Observation {
        time,
        event,
        weight: 1.,
    }
}
fn close(x: f64, y: f64) {
    assert!((x - y).abs() < 1e-10, "{x} vs {y}")
}

#[test]
fn patient_week_stress() {
    let data = trial();
    assert_eq!(data.len(), 929);
    assert_eq!(data.iter().filter(|o| o.event).count(), 452);
    let mut weeks = Vec::new();
    for o in &data {
        let mut entry = 0.;
        while entry < o.time {
            let end = o.time.min(entry + 7.);
            let exit = if o.event && end == o.time {
                Exit::Failure(end)
            } else {
                Exit::Censor(end)
            };
            weeks.push(Window {
                entry,
                exit,
                weight: 1.,
            });
            entry = end;
        }
    }
    assert_eq!(weeks.len(), 222012);
    let m = model(Family::Weibull);
    let f = m.fit(&data, 4).unwrap();
    assert!(f.converged);
    let mut g = [0.; 2];
    close(
        m.window_score(&weeks, &f.coefficients, &mut g).unwrap(),
        f.log_likelihood,
    );
    close(g[0], 0.);
    close(g[1], 0.);
    let curve = kaplan_meier(&data).unwrap();
    assert_eq!(curve.iter().find(|r| r.time >= 1826.25).unwrap().risk, 511);
}

#[test]
fn interval_scores_and_delayed_entry() {
    let m = model(Family::Exponential);
    let w = |entry, exit| Window {
        entry,
        exit,
        weight: 1.,
    };
    let rows = [
        w(0., Exit::Interval(0., 1.)),
        w(1., Exit::Interval(2., 3.)),
        w(2., Exit::Censor(3.)),
        w(3., Exit::Failure(4.)),
    ];
    let mut g = [0.];
    let ll = m.window_score(&rows, &[0.], &mut g).unwrap();
    close(ll, 2. * (-(-1_f64).exp()).ln_1p() - 3.);
    close(g[0], 2. / 1_f64.exp_m1() - 2.);
    assert!(
        m.fit_windows_from(&rows, &[vec![0.], vec![1.]])
            .unwrap()
            .converged
    );
    assert!(m
        .window_score(&[w(2., Exit::Interval(1., 3.))], &[0.], &mut g)
        .is_err());
    assert!(m
        .window_score(&[w(2., Exit::Interval(2., 2. + 1e-12))], &[0.], &mut g)
        .unwrap()
        .is_finite());
}

#[test]
fn import_cases() {
    let path = std::env::temp_dir().join(format!("survpsm-{}", std::process::id()));
    for (ext, raw, ok) in [
        (
            "csv",
            "event,other,time,weight\n1,\"a,b\",2,1\n0,foo,NaN,1\n",
            true,
        ),
        ("csv", "2,1\n.,0\n", true),
        (
            "json",
            r#"[{"event":true,"time":2},{"event":0,"time":null}]"#,
            true,
        ),
        ("csv", "time,event\n0,1\n", false),
        ("csv", "time,event\n1,0\nNA,2\n", false),
        ("csv", "time,time,event\n1,1,1\n", false),
        ("json", r#"[{"time":1,"event":"NaN"}]"#, false),
        ("json", r#"[{"time":2,"event":0,"weight":-1}]"#, false),
    ] {
        let file = path.with_extension(ext);
        std::fs::write(&file, raw).unwrap();
        let result = input::read(&file);
        std::fs::remove_file(file).unwrap();
        assert_eq!(result.is_ok(), ok);
        if let Ok(s) = result {
            assert_eq!((s.rows.len(), s.dropped), (1, 1));
            assert!(s.rows[0].event);
            close(s.rows[0].time, 2.);
        }
    }
}

#[test]
fn sandwich_against_scalar_formula() {
    let rows = [
        row(1., true),
        row(2., true),
        row(3., true),
        row(4., true),
        row(5., true),
        row(6., true),
    ];
    let m = model(Family::Exponential);
    let p = m.fit(&rows, 1).unwrap().coefficients;
    let s = rows.map(|r| 1. - r.time / 3.5);
    let ss = s.iter().map(|x| x * x).sum::<f64>();
    let ids = [0, 0, 1, 1, 2, 2];
    let v = |kind| m.sandwich(&rows, &p, kind).unwrap()[0];
    close(v(HC0), ss / 36.);
    close(v(HC1), ss / 30.);
    close(v(Hac(0)), v(HC0));
    close(
        v(Hac(1)),
        (ss + s.windows(2).map(|x| x[0] * x[1]).sum::<f64>()) / 36.,
    );
    let adjusted = |size, power| {
        s.chunks(size)
            .map(|x| {
                let h = x.iter().map(|v| v * v).sum::<f64>() / ss;
                x.iter().sum::<f64>().powi(2) / (1. - h).powi(power)
            })
            .sum::<f64>()
            / 36.
    };
    close(v(HC2), adjusted(1, 1));
    close(v(HC3), adjusted(1, 2));
    close(v(CRV1(&ids)), 1.5 * adjusted(2, 0));
    close(v(CRV2(&ids)), adjusted(2, 1));
    close(v(CRV3(&ids)), adjusted(2, 2));
    assert!(m.sandwich(&rows, &p, CRV1(&[1; 6])).is_err());
    assert!(m.sandwich(&rows, &p, Hac(6)).is_err());
    let boot = m.bootstrap(&rows, 50, 2, 42).unwrap();
    assert!(boot[0] > 0.);
    assert_eq!(boot, m.bootstrap(&rows, 50, 2, 42).unwrap());
}

#[test]
fn multiple_parameter_cluster_projection() {
    let rows = trial();
    let m = model(Family::Weibull);
    let p = m.fit(&rows, 3).unwrap().coefficients;
    let ids: Vec<u64> = (0..rows.len() as u64).collect();
    for (hc, cr) in [(HC1, CRV1(&ids)), (HC2, CRV2(&ids)), (HC3, CRV3(&ids))] {
        let a = m.sandwich(&rows, &p, hc).unwrap();
        let b = m.sandwich(&rows, &p, cr).unwrap();
        for (x, y) in a.into_iter().zip(b) {
            close(x, y)
        }
    }
}

#[test]
fn rank_separation_and_support() {
    let rows = [false, true, false, true].map(|switched| Period {
        id: switched as u64,
        switched,
        covariates: &[1., 1.],
    });
    let mut rows = rows;
    for (i, r) in rows.iter_mut().enumerate() {
        r.id = i as u64
    }
    assert_eq!(ipcw(&rows, 10.).unwrap_err(), "rank deficient design");
    for r in &mut rows {
        r.covariates = if r.switched { &[1., 1.] } else { &[1., 0.] }
    }
    assert!(ipcw(&rows, 10.).is_err());
    let s = Subject {
        treated_arm: true,
        time: 2.,
        event: true,
        exposed: 0.,
        administrative_end: 2.,
    };
    assert!(rpsftm_z(
        &[
            s,
            Subject {
                treated_arm: false,
                ..s
            }
        ],
        0.,
        false
    )
    .is_err());
}

#[test]
fn packed_resamples_and_thread_remainders() {
    let data = PairedBootstrap::new(&[[1, 1, 3, 0], [2, 0, 4, 1]]).unwrap();
    assert!(data.plan(&[0, 2]).is_err());
    assert!(PairedBootstrap::new(&[[u32::MAX, 0, 1, 0]]).is_err());
    let plan = data.plan(&[0, 0, 1, 0, 1, 1]).unwrap();
    let mut rates = [[0.; 2]; 3];
    plan.rates(0, &mut rates, 1.).unwrap();
    assert_eq!(rates, [[1., 0.], [1. / 3., 1. / 7.], [0., 0.25]]);
    let engine = ExponentialPsm::new(13, 1. / 12., 0.03, [0.9, 0.6]).unwrap();
    let mut values = vec![0.; 4099];
    engine
        .qaly_draws(&mut values, 3, |offset, r| {
            for (j, x) in r.iter_mut().enumerate() {
                *x = rates[(offset + j) % 3]
            }
            Ok(())
        })
        .unwrap();
    for (i, v) in values.iter().enumerate() {
        let [x, y] = rates[i % 3];
        close(*v, engine.qaly(x, y).unwrap())
    }
}

#[test]
fn km_ties_and_terminal_failure() {
    let km = kaplan_meier(&[row(1., true), row(1., false), row(2., true)]).unwrap();
    close(km[0].survival, 2. / 3.);
    close(km[0].se, (2_f64 / 27.).sqrt());
    close(km[1].se, 0.);
    close(km[1].survival, 0.);
}
