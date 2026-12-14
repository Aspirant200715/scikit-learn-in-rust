//! LYRL2004 vectors and independent topic judgments, joined by Reuters ID.
use super::{Prepared, Targets};
use crate::{
    cache::RCV1,
    quality::{Comparison, Score},
};
use anyhow::{Context, Result, ensure};
use flate2::read::MultiGzDecoder;
use serde::Serialize;
use sklearn_bench::{Job, sparse::TOPICS};
use std::{
    collections::HashMap,
    fs::{self, File},
    io::{BufRead, BufReader, BufWriter, Read, Write},
    path::Path,
};

type Judgments = HashMap<u32, u8>;

#[derive(Clone, Copy, Serialize)]
pub struct SparseReport {
    pub train_nnz: usize,
    pub test_nnz: usize,
    pub topics: [&'static str; TOPICS.len()],
    pub train_positive: [usize; TOPICS.len()],
    pub test_positive: [usize; TOPICS.len()],
}

pub struct Topics {
    truth: Vec<u8>,
    majority: u8,
    info: SparseReport,
}

fn judgments(input: impl Read) -> Result<Judgments> {
    let mut map = Judgments::new();
    let mut input = BufReader::new(input);
    let mut line = String::new();
    while input.read_line(&mut line)? != 0 {
        let mut fields = line.split_ascii_whitespace();
        let code = fields.next().context("missing topic")?;
        let id = fields.next().context("missing Reuters ID")?.parse()?;
        ensure!(
            fields.next() == Some("1") && fields.next().is_none(),
            "invalid topic judgment"
        );
        // Keep a zero mask for a document with only out-of-scope topics.
        let mask = map.entry(id).or_default();
        if let Some(bit) = TOPICS.iter().position(|&t| t == code) {
            *mask |= 1 << bit;
        }
        line.clear();
    }
    Ok(map)
}

fn vectors(
    dir: &Path,
    name: &str,
    inputs: impl IntoIterator<Item = impl Read>,
    rows: usize,
    width: usize,
    map: &mut Judgments,
) -> Result<(Vec<u8>, usize)> {
    let open = |part: &str| File::create(dir.join(format!("{name}.{part}"))).map(BufWriter::new);
    let mut offsets = open("offsets")?;
    let mut indices = open("indices")?;
    let mut values = open("values")?;
    let mut nnz = 0_usize;
    let mut masks = Vec::with_capacity(rows);
    offsets.write_all(&nnz.to_ne_bytes())?;
    let mut line = String::new();
    for file in inputs {
        let mut input = BufReader::new(file);
        while input.read_line(&mut line)? != 0 {
            ensure!(masks.len() < rows, "too many {name} vectors");
            let mut fields = line.split_ascii_whitespace();
            let id = fields
                .next()
                .context("missing document ID")?
                .parse::<u32>()?;
            masks.push(
                map.remove(&id)
                    .with_context(|| format!("missing judgments or duplicate document {id}"))?,
            );
            let mut previous = 0;
            for pair in fields {
                let (key, value) = pair.split_once(':').context("expected term:weight")?;
                let key = key.parse::<usize>()?;
                let value = value.parse::<f64>()?;
                ensure!(
                    key > previous && key <= width,
                    "bad term {key} in document {id}"
                );
                ensure!(
                    value.is_finite() && value > 0.,
                    "invalid TF-IDF weight in document {id}"
                );
                previous = key;
                indices.write_all(&(key - 1).to_ne_bytes())?;
                values.write_all(&value.to_ne_bytes())?;
                nnz += 1;
            }
            offsets.write_all(&nnz.to_ne_bytes())?;
            line.clear();
        }
    }
    ensure!(masks.len() == rows, "incorrect {name} document count");
    offsets.flush()?;
    indices.flush()?;
    values.flush()?;
    Ok((masks, nnz))
}

fn positives(labels: &[u8]) -> [usize; TOPICS.len()] {
    std::array::from_fn(|bit| labels.iter().filter(|&&m| m & (1 << bit) != 0).count())
}

pub(super) fn prepare(job: &Job) -> Result<Prepared> {
    let dir = tempfile::tempdir_in("target")?;
    let open = |i| RCV1.open(i).map(MultiGzDecoder::new);
    let mut map = judgments(open(0)?)?;
    ensure!(
        map.len() == job.train + job.test,
        "incorrect number of judged documents"
    );
    let (labels, train_nnz) = vectors(
        dir.path(),
        "train",
        [open(1)?],
        job.train,
        job.features,
        &mut map,
    )?;
    fs::write(dir.path().join("train.topics"), &labels)?;
    let train_positive = positives(&labels);
    let mut majority = 0;
    for (bit, &count) in train_positive.iter().enumerate() {
        majority |= u8::from(count * 2 > job.train) << bit;
    }
    let test = (2..6).map(open).collect::<Result<Vec<_>>>()?;
    let (truth, test_nnz) = vectors(dir.path(), "test", test, job.test, job.features, &mut map)?;
    ensure!(map.is_empty(), "unused topic judgments");
    ensure!(train_nnz > 0 && test_nnz > 0, "empty sparse split");
    let info = SparseReport {
        train_nnz,
        test_nnz,
        topics: TOPICS,
        train_positive,
        test_positive: positives(&truth),
    };
    Ok(Prepared {
        dir,
        targets: Targets::Topics(Topics {
            truth,
            majority,
            info,
        }),
    })
}

// Micro F1 pools the counts before division. Macro F1 weights all topics equally.
fn f1(truth: &[u8], predicted: impl Iterator<Item = u8>) -> [f64; 6] {
    let mut hits = [0_usize; TOPICS.len()];
    let mut totals = [0_usize; TOPICS.len()];
    for (&a, b) in truth.iter().zip(predicted) {
        for bit in 0..TOPICS.len() {
            hits[bit] += usize::from((a & b) >> bit & 1);
            totals[bit] += usize::from(a >> bit & 1) + usize::from(b >> bit & 1);
        }
    }
    let mut scores = [0.; 6];
    scores[0] =
        (2 * hits.iter().sum::<usize>()) as f64 / totals.iter().sum::<usize>().max(1) as f64;
    for i in 0..TOPICS.len() {
        scores[i + 2] = (2 * hits[i]) as f64 / totals[i].max(1) as f64;
    }
    scores[1] = scores[2..].iter().sum::<f64>() / TOPICS.len() as f64;
    scores
}

impl Topics {
    pub fn compare(&self, rust: &[f64], python: &[f64]) -> Result<(Vec<Score>, Comparison)> {
        for out in [rust, python] {
            ensure!(
                out.len() == self.truth.len()
                    && out
                        .iter()
                        .all(|&v| v.fract() == 0. && (0.0..16.).contains(&v)),
                "invalid topic masks"
            );
        }
        let a = f1(&self.truth, rust.iter().map(|&v| v as u8));
        let b = f1(&self.truth, python.iter().map(|&v| v as u8));
        let dummy = f1(&self.truth, std::iter::repeat(self.majority));
        let scores = [
            "Micro F1", "Macro F1", "CCAT F1", "ECAT F1", "GCAT F1", "MCAT F1",
        ]
        .into_iter()
        .enumerate()
        .map(|(i, name)| Score {
            name,
            higher_is_better: true,
            rust: a[i],
            python: b[i],
            dummy: Some(dummy[i]),
        })
        .collect();
        let hits = rust.iter().zip(python).filter(|(a, b)| a == b).count();
        Ok((
            scores,
            Comparison {
                name: "Exact topic-set agreement",
                value: hits as f64 / rust.len() as f64,
                test_counts: None,
                sparse: Some(self.info),
                entity_means: None,
            },
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sklearn_bench::{Case, Request};
    use sklearn_rust::array;

    #[test]
    fn unordered_judgments_and_empty_rows_match_a_tiny_dense_problem() -> Result<()> {
        let mut map = judgments(&b"GCAT 8 1\nECAT 4 1\nCCAT 8 1\nM11 6 1\nCCAT 2 1\n"[..])?;
        let dir = tempfile::tempdir()?;
        let (labels, nnz) = vectors(
            dir.path(),
            "train",
            [&b"2 1:0.3 3:0.4\n6\n8 2:0.8\n4 3:1\n"[..]],
            4,
            3,
            &mut map,
        )?;
        assert!(map.is_empty());
        assert_eq!((labels.as_slice(), nnz), (&[1, 0, 5, 2][..], 4));
        fs::write(dir.path().join("train.topics"), labels)?;
        let req = Request {
            job: Job {
                case: Case::Rcv1,
                train: 4,
                test: 2,
                features: 3,
                seed: 42,
                threads: 1,
                repeats: 1,
                batch_rows: None,
                average: None,
            },
            prepared: Some(dir.path().to_owned()),
        };
        let sparse = req.sparse(true)?;
        let dense = array![[0.3, 0., 0.4], [0., 0., 0.], [0., 0.8, 0.], [0., 0., 1.]];
        assert_eq!(sparse.to_dense(), dense);
        let y = &req.topic_labels()?[0];
        assert_eq!(y, &array![1, 0, 1, 0]);
        let mut estimator = crate::native::topic_classifier(42);
        // Sparse SGD uses a smaller bias step. Suppress bias for the parity check.
        estimator.options.fit_intercept = false;
        let a = estimator
            .fit(&sparse, y)
            .unwrap()
            .decision_function(&sparse)
            .unwrap();
        let b = estimator
            .fit(&dense, y)
            .unwrap()
            .decision_function(&dense)
            .unwrap();
        assert!(a.iter().zip(&b).all(|(x, y)| (x - y).abs() < 1e-12));
        Ok(())
    }

    #[test]
    fn duplicate_or_unmatched_ids_and_malformed_terms_fail() -> Result<()> {
        let dir = tempfile::tempdir()?;
        for bad in [
            "1 1:1\n1 1:1",
            "1 1:1\n3 1:1",
            "1 0:1\n2",
            "1 3:1\n2",
            "1 1:1 1:1\n2",
            "1 2:1 1:1\n2",
            "1 1:NaN\n2",
        ] {
            let mut map = judgments(&b"ECAT 1 1\nCCAT 2 1\n"[..])?;
            assert!(vectors(dir.path(), "train", [bad.as_bytes()], 2, 2, &mut map).is_err());
        }
        Ok(())
    }

    #[test]
    fn topic_f1_pools_counts_before_averaging_and_includes_absent_topics() {
        let scores = f1(&[3, 1, 4], [1, 1, 2].into_iter());
        assert_eq!(scores, [4. / 7., 0.25, 1., 0., 0., 0.]);
    }
}
