use super::{Prepared, Targets, write_train};
use crate::quality::{Comparison, Score};
use anyhow::{Error, Result, ensure};
use sklearn_bench::{BATCH_ROWS, Job};
use sklearn_rust::{
    Labels, Matrix, Vector, dummy::DummyClassifier, metrics::native::ClassificationStats,
};
use std::{
    fs::File,
    io::{BufWriter, Read, Write},
};
use tempfile::TempDir;

fn hands(
    input: impl Read,
    rows: usize,
    mut emit: impl FnMut([f64; 10], u8) -> Result<()>,
) -> Result<()> {
    let mut csv = csv::ReaderBuilder::new()
        .has_headers(false)
        .from_reader(input);
    let mut row = csv::StringRecord::new();
    for _ in 0..rows {
        ensure!(
            csv.read_record(&mut row)? && row.len() == 11,
            "expected five cards and one class"
        );
        let mut features = [0.; 10];
        let mut seen = 0_u64;
        for i in (0..10).step_by(2) {
            let suit = row[i].parse::<u8>()?;
            let rank = row[i + 1].parse::<u8>()?;
            ensure!(
                (1..=4).contains(&suit) && (1..=13).contains(&rank),
                "invalid card"
            );
            let bit = 1_u64 << (13 * (suit - 1) + rank - 1);
            ensure!(seen & bit == 0, "duplicate card");
            seen |= bit;
            features[i] = suit.into();
            features[i + 1] = rank.into();
        }
        let label = row[10].parse::<u8>()?;
        ensure!(label < 10, "invalid hand class");
        emit(features, label)?;
    }
    ensure!(!csv.read_record(&mut row)?, "extra hands");
    Ok(())
}

pub(super) fn prepare(job: &Job, train: impl Read, test: impl Read) -> Result<Prepared> {
    let mut x = Vec::with_capacity(job.train * 10);
    let mut y = Vec::with_capacity(job.train);
    hands(train, job.train, |features, class| {
        x.extend(features);
        y.push(usize::from(class));
        Ok(())
    })?;
    let x = Matrix::from_shape_vec((job.train, 10), x)?;
    let y = Labels::from_vec(y);
    let majority = DummyClassifier::fit(&x, &y)
        .and_then(|d| d.predict(&Matrix::zeros((1, 10))))
        .map_err(Error::msg)?[0];
    let dir = tempfile::tempdir_in("target")?;
    write_train(&dir, &x, &Vector::from_iter(y.iter().map(|&k| k as f64)))?;
    let mut features = BufWriter::new(File::create(dir.path().join("test"))?);
    let mut truth = BufWriter::new(File::create(dir.path().join("truth"))?);
    hands(test, job.test, |x, label| {
        features.write_all(bytemuck::cast_slice(&x))?;
        truth.write_all(&[label])?;
        Ok(())
    })?;
    features.flush()?;
    truth.flush()?;
    Ok(Prepared {
        dir,
        targets: Targets::Poker { majority },
    })
}

pub fn compare(dir: &TempDir, rows: usize, majority: usize) -> Result<(Vec<Score>, Comparison)> {
    let mut files = ["truth", "rust", "python"]
        .map(|id| File::open(dir.path().join(id)))
        .into_iter()
        .collect::<std::io::Result<Vec<_>>>()?;
    let mut stats = [
        ClassificationStats::default(),
        ClassificationStats::default(),
        ClassificationStats::default(),
    ];
    let mut agreement = 0;
    let mut buf = [0; BATCH_ROWS];
    for offset in (0..rows).step_by(BATCH_ROWS) {
        let n = BATCH_ROWS.min(rows - offset);
        let mut read = |file: &mut File| -> Result<Labels> {
            file.read_exact(&mut buf[..n])?;
            ensure!(buf[..n].iter().all(|&v| v < 10), "invalid predicted hand");
            Ok(Labels::from_iter(buf[..n].iter().map(|&v| usize::from(v))))
        };
        let truth = read(&mut files[0])?;
        let rust = read(&mut files[1])?;
        let python = read(&mut files[2])?;
        agreement += rust.iter().zip(&python).filter(|(a, b)| a == b).count();
        for (state, labels) in stats
            .iter_mut()
            .zip([rust, python, Labels::from_elem(n, majority)])
        {
            state.partial_fit(&truth, &labels).map_err(Error::msg)?;
        }
    }
    for file in &mut files {
        ensure!(file.read(&mut [0])? == 0, "extra labels");
    }
    let score =
        |name, get: fn(&ClassificationStats) -> sklearn_rust::Result<f64>| -> Result<Score> {
            Ok(Score {
                name,
                higher_is_better: true,
                rust: get(&stats[0]).map_err(Error::msg)?,
                python: get(&stats[1]).map_err(Error::msg)?,
                dummy: Some(get(&stats[2]).map_err(Error::msg)?),
            })
        };
    let scores = vec![
        score("Accuracy", ClassificationStats::accuracy)?,
        score("Macro F1", |s| {
            Ok((0..10)
                .map(|k| s.f1(k))
                .sum::<sklearn_rust::Result<f64>>()?
                / 10.)
        })?,
        score("Balanced accuracy", ClassificationStats::balanced_accuracy)?,
    ];
    Ok((
        scores,
        Comparison {
            name: "Label agreement",
            value: agreement as f64 / rows as f64,
            test_counts: Some((0..10).map(|k| stats[0].support(k)).collect()),
            sparse: None,
            entity_means: None,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use sklearn_bench::{Case, Request, predict_batches};
    use sklearn_rust::metrics::native;

    #[test]
    fn invalid_cards_and_classes_are_rejected() {
        for bad in [
            "1,1,1,1,2,2,3,3,4,4,2",
            "5,1,1,2,2,2,3,3,4,4,1",
            "1,14,1,2,2,2,3,3,4,4,0",
            "1,1,1,2,2,2,3,3,4,4,10",
        ] {
            assert!(hands(bad.as_bytes(), 1, |_, _| Ok(())).is_err());
        }
    }

    #[test]
    fn last_short_batch_is_counted_and_missing_predictions_fail() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let n = BATCH_ROWS + 1;
        let truth = Labels::from_iter((0..n).map(|i| i % 2));
        let mut pred = truth.clone();
        pred[n - 1] = 1;
        let bytes = |labels: &Labels| labels.iter().map(|&v| v as u8).collect::<Vec<_>>();
        std::fs::write(dir.path().join("truth"), bytes(&truth))?;
        std::fs::write(dir.path().join("python"), bytes(&truth))?;
        let features = pred.mapv(|v| v as f64);
        std::fs::write(
            dir.path().join("test"),
            bytemuck::cast_slice::<_, u8>(features.as_slice().unwrap()),
        )?;
        let request = Request {
            job: Job {
                case: Case::Poker,
                batch_rows: None,
                average: None,
                train: 1,
                test: n,
                features: 1,
                seed: 0,
                threads: 1,
                repeats: 1,
            },
            prepared: Some(dir.path().to_owned()),
        };
        predict_batches(
            &request,
            "rust",
            std::convert::identity,
            |x| Ok(x.column(0).mapv(|v| v as u8).to_vec()),
            Ok,
        )?;
        let (scores, agreement) = compare(&dir, n, 0)?;
        assert_eq!(
            scores[0].rust,
            native::accuracy_score(&truth, &pred).unwrap()
        );
        assert_eq!(agreement.value, scores[0].rust);
        assert_eq!(
            scores[2].rust,
            native::balanced_accuracy_score(&truth, &pred).unwrap()
        );
        let f1: f64 = (0..10)
            .map(|k| native::f1_score(&truth, &pred, k).unwrap())
            .sum();
        assert_eq!(scores[1].rust, f1 / 10.);
        std::fs::write(dir.path().join("rust"), &bytes(&pred)[..n - 1])?;
        assert!(compare(&dir, n, 0).is_err());
        Ok(())
    }
}
