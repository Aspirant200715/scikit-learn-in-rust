//! Target-first numeric CSV with an official training pool and fixed test suffix.
use super::{Prepared, Targets};
use anyhow::{Result, ensure};
use sklearn_bench::Job;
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
    let mut features = vec![0_f64; job.features];
    let mut train = BufWriter::new(File::create(dir.path().join("train"))?);
    let mut test = BufWriter::new(File::create(dir.path().join("test"))?);
    let mut labels = BufWriter::new(tempfile::tempfile_in(dir.path())?);
    let mut truth = Vector::zeros(job.test);
    let mut sum = 0.;
    for i in 0..pool + job.test {
        ensure!(
            csv.read_record(&mut record)? && record.len() == job.features + 1,
            "unexpected numeric schema or missing row {}",
            i + 1
        );
        let target = record[0].parse::<f64>()?;
        ensure!(
            target.fract() == 0. && (1922.0..=2011.0).contains(&target),
            "invalid release year"
        );
        for (cell, text) in features.iter_mut().zip(record.iter().skip(1)) {
            *cell = text.parse()?;
            ensure!(cell.is_finite(), "non-finite feature at row {}", i + 1);
        }
        if i < job.train {
            train.write_all(bytemuck::cast_slice(&features))?;
            labels.write_all(&target.to_ne_bytes())?;
            sum += target;
        } else if i >= pool {
            test.write_all(bytemuck::cast_slice(&features))?;
            truth[i - pool] = target;
        }
    }
    ensure!(!csv.read_record(&mut record)?, "extra numeric records");
    labels.rewind()?;
    io::copy(labels.get_mut(), &mut train)?;
    train.flush()?;
    test.flush()?;
    let dummy = vec![sum / job.train as f64; job.test];
    Ok(Prepared {
        dir,
        targets: Targets::Dense { truth, dummy },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use sklearn_bench::{Case, Request, training_batches};

    #[test]
    fn training_prefix_skips_unused_songs_without_shifting_the_holdout() -> Result<()> {
        let job = Job {
            case: Case::Year,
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
