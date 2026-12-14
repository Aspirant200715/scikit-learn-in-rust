//! Target-first numeric CSV with an official training pool and fixed test suffix.
use super::{Prepared, Targets};
use anyhow::{Result, ensure};
use sklearn_bench::{Case, Job};
use sklearn_rust::Vector;
use std::{
    fs::File,
    io::{self, BufWriter, Read, Seek, Write},
};
use tempfile::TempDir;

pub(super) fn prepare(job: &Job, input: impl Read, pool: usize, dir: TempDir) -> Result<Prepared> {
    ensure!(
        job.train > 0 && job.train <= pool,
        "invalid training prefix"
    );
    let mut csv = csv::ReaderBuilder::new()
        .has_headers(false)
        .from_reader(input);
    let mut record = csv::StringRecord::new();
    // Even a projection must validate every original column, including
    // derived features that neither worker will receive.
    let width = if job.case == Case::Susy {
        ensure!(matches!(job.features, 8 | 18), "invalid SUSY projection");
        job.case.spec().5
    } else {
        job.features
    };
    let mut features = vec![0_f64; width];
    let mut train = BufWriter::new(File::create(dir.path().join("train"))?);
    let mut test = BufWriter::new(File::create(dir.path().join("test"))?);
    let mut labels = BufWriter::new(tempfile::tempfile_in(dir.path())?);
    let mut truth = Vector::zeros(job.test);
    let mut sum = 0.;
    for i in 0..pool + job.test {
        ensure!(
            csv.read_record(&mut record)? && record.len() == width + 1,
            "unexpected numeric schema or missing row {}",
            i + 1
        );
        let target = record[0].parse::<f64>()?;
        if job.case.online() {
            ensure!(
                matches!(target, 0. | 1.),
                "invalid binary label on row {}",
                i + 1
            );
        } else {
            ensure!(
                target.fract() == 0. && (1922.0..=2011.0).contains(&target),
                "invalid release year"
            );
        }
        for (cell, text) in features.iter_mut().zip(record.iter().skip(1)) {
            *cell = text.parse()?;
            ensure!(cell.is_finite(), "non-finite feature at row {}", i + 1);
        }
        let selected = bytemuck::cast_slice(&features[..job.features]);
        if i < job.train {
            train.write_all(selected)?;
            labels.write_all(&target.to_ne_bytes())?;
            sum += target;
        } else if i >= pool {
            test.write_all(selected)?;
            truth[i - pool] = target;
        }
    }
    ensure!(!csv.read_record(&mut record)?, "extra numeric records");
    labels.rewind()?;
    io::copy(labels.get_mut(), &mut train)?;
    train.flush()?;
    test.flush()?;
    let mean = sum / job.train as f64;
    let dummy = if job.case.online() {
        [1. - mean, mean].repeat(job.test)
    } else {
        vec![mean; job.test]
    };
    Ok(Prepared {
        dir,
        targets: Targets::Dense { truth, dummy },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use sklearn_bench::{Request, training_batches};

    #[test]
    fn susy_projection_validates_the_discarded_columns_and_preserves_the_split() -> Result<()> {
        let csv = "1,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18\n\
                   0,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19\n\
                   0,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20\n";
        for features in [8, 18] {
            let job = Job {
                case: Case::Susy,
                train: 1,
                test: 1,
                features,
                seed: 42,
                threads: 1,
                repeats: 1,
                batch_rows: Some(1),
                average: Some(false),
            };
            let data = prepare(&job, csv.as_bytes(), 2, tempfile::tempdir()?)?;
            let Targets::Dense { truth, dummy } = data.targets else {
                unreachable!()
            };
            assert_eq!(truth.to_vec(), [0.]);
            assert_eq!(dummy, [0., 1.]);
            let req = Request {
                job,
                prepared: Some(data.dir.path().into()),
            };
            let (train, labels) = req.split(true)?;
            assert_eq!(train[[0, features - 1]], features as f64);
            assert_eq!(labels.to_vec(), [1.]);
            assert_eq!(
                req.split(false)?.0[[0, features - 1]],
                (features + 2) as f64
            );
            for bad in [csv.replace(",19\n", ",NaN\n"), csv.replace(",20\n", "\n")] {
                assert!(prepare(&req.job, bad.as_bytes(), 2, tempfile::tempdir()?).is_err());
            }
        }
        Ok(())
    }

    #[test]
    fn online_updates_preserve_classes_clock_and_prior_across_chunk_boundaries() -> Result<()> {
        let csv = "0,0.3,-0.2\n0,1,2\n1,1.1,0.2\n0,1,1\n1,1.7,1.2\n1,10,10\n0,0,0\n1,2,1\n";
        let job = Job {
            case: Case::Higgs,
            average: Some(true),
            train: 5,
            test: 2,
            features: 2,
            seed: 42,
            threads: 1,
            repeats: 1,
            batch_rows: Some(2),
        };
        let data = prepare(&job, csv.as_bytes(), 6, tempfile::tempdir()?)?;
        let Targets::Dense { truth, dummy } = data.targets else {
            unreachable!()
        };
        assert_eq!(dummy, [0.6, 0.4, 0.6, 0.4]);
        assert_eq!(truth.to_vec(), [0., 1.]);
        let mut req = Request {
            job,
            prepared: Some(data.dir.path().into()),
        };
        let a = crate::native::run(&req)?;
        req.job.batch_rows = Some(5);
        let b = crate::native::run(&req)?;
        assert_eq!(a.predictions.len(), 4);
        for (a, b) in a.predictions.iter().zip(b.predictions) {
            assert!((a - b).abs() < 1e-12);
        }
        assert!(
            prepare(
                &req.job,
                csv.replace("1,10", "2,10").as_bytes(),
                6,
                tempfile::tempdir()?
            )
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn training_prefix_skips_unused_songs_without_shifting_the_holdout() -> Result<()> {
        let job = Job {
            case: Case::Year,
            average: None,
            train: 3,
            test: 2,
            features: 2,
            seed: 42,
            threads: 1,
            repeats: 1,
            batch_rows: Some(2),
        };
        let csv = "1990,1,2\n1991,3,4\n1992,4,5\n2000,0,0\n2001,10,1\n2002,11,2\n";
        let data = prepare(&job, csv.as_bytes(), 4, tempfile::tempdir()?)?;
        let Targets::Dense { truth, dummy } = data.targets else {
            unreachable!()
        };
        assert_eq!(truth.to_vec(), [2001., 2002.]);
        assert_eq!(dummy, [1991., 1991.]);
        let req = Request {
            job,
            prepared: Some(data.dir.path().into()),
        };
        let (x, y) = req.split(true)?;
        assert_eq!(req.split(false)?.0.column(0).to_vec(), [10., 11.]);
        let mut offset = 0;
        training_batches(&req, 2, |chunk, labels| {
            for (row, label) in chunk.rows().into_iter().zip(labels) {
                assert_eq!(row, x.row(offset));
                assert_eq!(label, y[offset]);
                offset += 1;
            }
            Ok(())
        })?;
        assert_eq!(offset, 3);
        let stream = crate::native::run(&req)?;
        let dense = crate::native::run(&Request {
            job: Job {
                batch_rows: None,
                ..req.job
            },
            ..req
        })?;
        for (a, b) in stream.predictions.iter().zip(dense.predictions) {
            assert!((a - b).abs() < 1e-9);
        }
        let bad = csv.replace("2000,0", "2000,NaN");
        assert!(prepare(&req.job, bad.as_bytes(), 4, tempfile::tempdir()?).is_err());
        Ok(())
    }
}
