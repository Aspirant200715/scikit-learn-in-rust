use super::Split;
use anyhow::{Result, ensure};
use sklearn_rust::{Matrix, Vector};
use std::io::Read;

const FIELDS: &str = "instant,dteday,season,yr,mnth,hr,holiday,weekday,workingday,weathersit,temp,atemp,hum,windspeed,casual,registered,cnt";

pub(super) fn load(input: impl Read) -> Result<Split> {
    let mut reader = csv::Reader::from_reader(input);
    ensure!(
        reader.headers()?.iter().eq(FIELDS.split(',')),
        "unexpected Bike Sharing schema"
    );
    let mut x = [Vec::new(), Vec::new()];
    let mut y = [Vec::new(), Vec::new()];
    let mut previous = None;
    for row in reader.records() {
        let r = row?;
        let year: usize = r[3].parse()?;
        let month: usize = r[4].parse()?;
        let hour: usize = r[5].parse()?;
        let holiday: usize = r[6].parse()?;
        let day: usize = r[7].parse()?;
        let work: usize = r[8].parse()?;
        ensure!(
            year <= 1
                && (1..=12).contains(&month)
                && hour < 24
                && holiday < 2
                && day < 7
                && work < 2,
            "invalid Bike Sharing calendar fields"
        );
        ensure!(
            r[1].starts_with(&format!("{}-{month:02}-", 2011 + year)),
            "inconsistent rental date"
        );
        let time = (r[1].to_owned(), hour);
        ensure!(
            previous.as_ref().is_none_or(|p| *p < time),
            "rental hours out of order"
        );
        previous = Some(time);
        // All features are known before the forecast year. In particular,
        // casual + registered = cnt, so neither component can be a predictor.
        let mut features = [0.; 68];
        features[work * 24 + hour] = 1.;
        features[48 + month - 1] = 1.;
        features[60 + day] = 1.;
        features[67] = holiday as f64;
        x[year].extend(features);
        y[year].push(f64::from(r[16].parse::<u32>()?));
    }
    let [train, test] = x;
    let [y, truth] = y;
    ensure!(
        !y.is_empty() && !truth.is_empty(),
        "expected both rental years"
    );
    Ok(Split {
        x: Matrix::from_shape_vec((y.len(), 68), train)?,
        test: Matrix::from_shape_vec((truth.len(), 68), test)?,
        y: Vector::from_vec(y),
        truth: Vector::from_vec(truth),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use sklearn_rust::dummy::{DummyRegressor, Statistic};

    #[test]
    fn future_counts_and_outcome_components_cannot_change_the_fit() -> Result<()> {
        let rows = format!(
            "{FIELDS}\n\
            1,2011-01-01,1,0,1,0,0,6,0,1,0.2,0.3,0.4,0.5,1,4,5\n\
            2,2012-01-01,1,1,1,1,0,0,0,1,0.2,0.3,0.4,0.5,1,7,8\n"
        );
        let a = load(rows.as_bytes())?;
        let b = load(
            rows.replace("1,4,5", "4,1,5")
                .replace("1,7,8", "1,999,1000")
                .as_bytes(),
        )?;
        assert_eq!(a.x, b.x);
        assert_eq!(a.test, b.test);
        assert_ne!(a.truth, b.truth);
        for data in [a, b] {
            let dummy = DummyRegressor::fit(&data.x, &data.y, Statistic::Mean).unwrap();
            assert_eq!(dummy.constant(), 5.);
        }
        assert!(load(rows.replace("2012-01-01", "2011-01-01").as_bytes()).is_err());
        Ok(())
    }
}
