//! Complete-case import. Structural errors and invalid nonmissing fields are fatal.
use crate::Observation;
use serde_json::Value;
use std::path::Path;

pub struct Sample {
    pub rows: Vec<Observation>,
    pub dropped: usize,
}

fn number(raw: &str) -> Result<Option<f64>, String> {
    let s = raw.trim();
    if ["", "na", "nan", "n/a", "null", "."]
        .iter()
        .any(|m| s.eq_ignore_ascii_case(m))
    {
        return Ok(None);
    }
    s.parse::<f64>()
        .ok()
        .filter(|x| x.is_finite())
        .map(Some)
        .ok_or_else(|| format!("invalid number {s:?}"))
}

impl Sample {
    fn add(&mut self, t: &str, d: &str, w: &str) -> Result<(), String> {
        let (t, d, w) = (number(t)?, number(d)?, number(w)?);
        if t.is_some_and(|x| x <= 0.)
            || w.is_some_and(|x| x <= 0.)
            || d.is_some_and(|x| x != 0. && x != 1.)
        {
            return Err("expected positive time and weight, binary event".into());
        }
        if let (Some(time), Some(event), Some(weight)) = (t, d, w) {
            self.rows.push(Observation {
                time,
                event: event == 1.,
                weight,
            })
        } else {
            self.dropped += 1
        }
        Ok(())
    }
}

/// CSV (named or positional time,event[,weight]) or JSON array of named records.
pub fn read(path: impl AsRef<Path>) -> Result<Sample, String> {
    let path = path.as_ref();
    let file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let mut out = Sample {
        rows: Vec::new(),
        dropped: 0,
    };
    if path
        .extension()
        .is_some_and(|x| x.eq_ignore_ascii_case("json"))
    {
        let values: Vec<Value> = serde_json::from_reader(file).map_err(|e| e.to_string())?;
        let weighted = values.iter().any(|v| v.get("weight").is_some());
        for (i, v) in values.iter().enumerate() {
            if !v.is_object() {
                return Err(format!("expected object at row {}", i + 1));
            }
            let field = |k: &str| match &v[k] {
                Value::Null => String::new(),
                Value::String(s) => s.clone(),
                Value::Bool(b) if k == "event" => u8::from(*b).to_string(),
                x => x.to_string(),
            };
            let weight = field("weight");
            out.add(
                &field("time"),
                &field("event"),
                if weighted { &weight } else { "1" },
            )
            .map_err(|e| format!("row {}: {e}", i + 1))?;
        }
    } else {
        let mut csv = csv::ReaderBuilder::new()
            .has_headers(false)
            .trim(csv::Trim::All)
            .from_reader(file);
        let mut cols = (0, 1, None);
        for (i, row) in csv.records().enumerate() {
            let r = row.map_err(|e| e.to_string())?;
            if i == 0 {
                let index = |k: &str| r.iter().position(|x| x.eq_ignore_ascii_case(k));
                if let (Some(t), Some(d)) = (index("time"), index("event")) {
                    for k in ["time", "event", "weight"] {
                        if r.iter().filter(|x| x.eq_ignore_ascii_case(k)).count() > 1 {
                            return Err(format!("duplicate {k}"));
                        }
                    }
                    cols = (t, d, index("weight"));
                    continue;
                }
                if !(2..=3).contains(&r.len()) {
                    return Err("expected time,event[,weight]".into());
                }
                cols.2 = (r.len() == 3).then_some(2)
            }
            out.add(&r[cols.0], &r[cols.1], cols.2.map_or("1", |w| &r[w]))
                .map_err(|e| format!("row {}: {e}", i + 1))?;
        }
    }
    if out.rows.is_empty() {
        return Err("no complete observations".into());
    }
    Ok(out)
}
