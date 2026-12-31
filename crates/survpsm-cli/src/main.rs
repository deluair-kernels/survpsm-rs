use survpsm_core::{Family::*, *};
fn run() -> std::result::Result<(), String> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let usage="usage: survpsm fit FAMILY FILE [STARTS] | survival FAMILY TIME PARAM... | qaly PFS_RATE OS_RATE";
    let number = |s: &str| s.parse::<f64>().map_err(|_| "invalid number");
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
    let family = match name {
        "exp" => Exponential,
        "weibull" => Weibull,
        "gompertz" => Gompertz,
        "lnorm" => LogNormal,
        "llogis" => LogLogistic,
        "gg" => GeneralizedGamma,
        "gf" => GeneralizedF,
        _ => return Err("unknown family".into()),
    };
    let model = Model { family, cure };
    match args[0].as_str() {
        "fit" if args.len() <= 4 => {
            let raw = std::fs::read_to_string(&args[2]).map_err(|e| e.to_string())?;
            let mut rows = Vec::new();
            for line in raw.lines() {
                let fields: Vec<_> = line.split(',').map(str::trim).collect();
                if !(2..=3).contains(&fields.len()) {
                    return Err("expected time,event[,weight]".into());
                }
                rows.push(Observation {
                    time: number(fields[0])?,
                    event: match fields[1] {
                        "1" => true,
                        "0" => false,
                        _ => return Err("expected event 0/1".into()),
                    },
                    weight: number(fields.get(2).unwrap_or(&"1"))?,
                })
            }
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
            if !fit.converged {
                return Err("fit did not converge".into());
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
