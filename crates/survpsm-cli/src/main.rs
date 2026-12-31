use survpsm_core::{Family::*, *};
fn run() -> std::result::Result<(), String> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let usage="usage: survpsm fit FAMILY FILE [STARTS] | survival FAMILY TIME PARAM... | km FILE TIME | qaly PFS_RATE OS_RATE";
    let number = |s: &str| s.parse::<f64>().map_err(|_| "invalid number");
    if args.len() == 3 && args[0] == "km" {
        let sample = input::read(&args[1])?;
        let t = number(&args[2])?;
        let curve = empirical::kaplan_meier(&sample.rows)?;
        if !(t >= 0. && t <= curve.last().unwrap().time) {
            return Err("outside observed follow-up".into());
        }
        let (s, se) = curve
            .iter()
            .rev()
            .find(|step| step.time <= t)
            .map_or((1., 0.), |step| (step.survival, step.se));
        println!(
            "survival={s} se={se} risk={} dropped={}",
            sample.rows.iter().filter(|o| o.time >= t).count(),
            sample.dropped
        );
        return Ok(());
    }
    if args.len() == 3 && args[0] == "qaly" {
        let engine = economic::ExponentialPsm::new(240, 1. / 12., 0.035, [0.82, 0.54])?;
        println!("{}", engine.qaly(number(&args[1])?, number(&args[2])?)?);
        return Ok(());
    }
    if args.len() < 3 {
        return Err(usage.into());
    }
    let (cure, name) = match args[1].split_once(':') {
        Some(("mix", s)) => (Cure::Mixture, s),
        Some(("nonmix", s)) => (Cure::NonMixture, s),
        _ => (Cure::None, args[1].as_str()),
    };
    let knots: Vec<f64> = name.split(',').skip(1).map(number).collect::<Result<_>>()?;
    let family = match name.split(',').next().unwrap() {
        "exp" => Exponential,
        "weibull" => Weibull,
        "gompertz" => Gompertz,
        "lnorm" => LogNormal,
        "llogis" => LogLogistic,
        "gg" => GeneralizedGamma,
        "gf" => GeneralizedF,
        "hazard" => Spline(Link::Hazard, &knots),
        "odds" => Spline(Link::Odds, &knots),
        "probit" => Spline(Link::Probit, &knots),
        _ => return Err("unknown family".into()),
    };
    if !knots.is_empty() && !matches!(family, Spline(..)) {
        return Err("unexpected knots".into());
    }
    let model = Model { family, cure };
    match args[0].as_str() {
        "fit" if args.len() <= 4 => {
            let sample = input::read(&args[2])?;
            let rows = sample.rows;
            println!(
                "n={} failures={} dropped={}",
                rows.len(),
                rows.iter().filter(|r| r.event).count(),
                sample.dropped
            );
            let fit = model.fit(
                &rows,
                args.get(3)
                    .map_or(Ok(5), |s| s.parse())
                    .map_err(|_| "invalid start count")?,
            )?;
            println!(
                "log_likelihood={} coefficients={:?} converged={} max_score={}",
                fit.log_likelihood, fit.coefficients, fit.converged, fit.max_score
            );
            let k = model.dim() as f64;
            println!(
                "iterations={} aic={} bic={}",
                fit.iterations,
                2. * (k - fit.log_likelihood),
                k * (rows.len() as f64).ln() - 2. * fit.log_likelihood
            );
            if !fit.converged {
                return Err("fit did not converge".into());
            }
            for (label, cov) in [
                ("model", model.covariance(&rows, &fit.coefficients)),
                (
                    "hc0",
                    model.sandwich(&rows, &fit.coefficients, inference::Variance::HC0),
                ),
            ] {
                match cov {
                    Ok(v) => println!(
                        "{label}_se={:?}",
                        (0..model.dim())
                            .map(|i| v[i * (model.dim() + 1)].sqrt())
                            .collect::<Vec<_>>()
                    ),
                    Err(e) => eprintln!("{label} covariance unavailable: {e}"),
                }
            }
        }
        "survival" => {
            let p = args[3..]
                .iter()
                .map(|s| number(s))
                .collect::<std::result::Result<Vec<_>, _>>()?;
            println!("{}", model.survival(number(&args[2])?, &p)?)
        }
        _ => return Err(usage.into()),
    }
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(2)
    }
}
