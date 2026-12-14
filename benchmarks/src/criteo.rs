//! Compact same-host rows, expanded into at most one CSR batch at a time.
use crate::{Phase, Request, measure_passes};
use anyhow::{Context, Error, Result, ensure};
use sklearn_rust::{Labels, csr::CsrMatrix};
use std::{
    fs::File,
    hint::black_box,
    io::{BufReader, Read, Write},
    time::{Duration, Instant},
};

pub const NUMERIC: usize = 13;
pub const CATEGORICAL: usize = 26;
pub const MAX_BATCH_ROWS: usize = 65_536;
const WORDS: usize = CATEGORICAL + NUMERIC;

/// 26 zero-padded (24-bit bucket, signed 8-bit sum) words and 13 f32s.
/// Only training rows carry a label byte. At most 157 bytes per display.
pub fn write_row(
    out: &mut impl Write,
    width: usize,
    label: Option<u8>,
    row: &[(usize, f64)],
) -> Result<()> {
    ensure!(width <= 1 << 24 && row.len() <= WORDS, "invalid Criteo row");
    let mut words = [0_u32; WORDS];
    for (i, &(col, value)) in row.iter().enumerate() {
        if col < width {
            ensure!(i < CATEGORICAL, "too many Criteo buckets");
            words[i] = (col as u32) << 8 | u32::from(value as i8 as u8);
        } else {
            ensure!(col - width < NUMERIC, "invalid numeric column");
            words[CATEGORICAL + (col - width)] = (value as f32).to_bits();
        }
    }
    if let Some(y) = label {
        out.write_all(&[y])?;
    }
    out.write_all(bytemuck::cast_slice(&words))?;
    Ok(())
}

/// Both engines consume the same rounded features, promoted to f64 for SGD.
pub fn batches(
    request: &Request,
    training: bool,
    mut consume: impl FnMut(CsrMatrix, Labels) -> Result<()>,
) -> Result<()> {
    let job = &request.job;
    let batch = job.batch_rows.context("missing Criteo batch size")?;
    ensure!(
        job.case.criteo()
            && job.features == job.case.spec().5
            && !job.average.unwrap_or(false)
            && (1..=MAX_BATCH_ROWS).contains(&batch),
        "invalid Criteo job"
    );
    let width = job.features - NUMERIC;
    let dir = request.prepared.as_ref().context("missing Criteo inputs")?;
    let (name, rows) = if training {
        ("train", job.train)
    } else {
        ("test", job.test)
    };
    let mut input = BufReader::new(File::open(dir.join(name))?);
    for start in (0..rows).step_by(batch) {
        let n = batch.min(rows - start);
        let mut offsets = Vec::with_capacity(n + 1);
        let mut indices = Vec::with_capacity(n * WORDS);
        let mut values = Vec::with_capacity(n * WORDS);
        let mut labels = Vec::with_capacity(if training { n } else { 0 });
        offsets.push(0);
        let mut words = [0_u32; WORDS];
        for _ in 0..n {
            if training {
                let mut y = [0];
                input.read_exact(&mut y)?;
                ensure!(y[0] <= 1, "invalid staged Criteo label");
                labels.push(usize::from(y[0]));
            }
            input.read_exact(bytemuck::cast_slice_mut(&mut words))?;
            for &word in &words[..CATEGORICAL] {
                if word == 0 {
                    break;
                }
                let col = (word >> 8) as usize;
                let count = word as i8;
                ensure!(
                    col < width && count != 0 && count.unsigned_abs() <= 26,
                    "invalid Criteo bucket"
                );
                indices.push(col);
                values.push(f64::from(count));
            }
            for (i, &word) in words[CATEGORICAL..].iter().enumerate() {
                let value = f32::from_bits(word);
                if value != 0. {
                    indices.push(width + i);
                    values.push(f64::from(value));
                }
            }
            offsets.push(values.len());
        }
        let x = CsrMatrix::new((n, job.features), offsets, indices, values).map_err(Error::msg)?;
        consume(x, Labels::from_vec(labels))?;
    }
    ensure!(input.read(&mut [0])? == 0, "extra Criteo {name} rows");
    Ok(())
}

pub fn predict_batches<I, O>(
    request: &Request,
    convert: impl Fn(CsrMatrix) -> Result<I>,
    predict: impl Fn(&I) -> Result<O>,
    extract: impl Fn(O) -> Result<Vec<f64>>,
) -> Result<(Phase, Vec<f64>)> {
    let job = &request.job;
    measure_passes(job.test, job.repeats, |save| {
        let mut predictions = Vec::new();
        let mut elapsed = Duration::ZERO;
        batches(request, false, |x, _| {
            let n = x.shape().0;
            let batch = convert(x)?;
            let start = Instant::now();
            let result = black_box(predict(&batch)?);
            elapsed += start.elapsed();
            if save {
                let pairs = extract(result)?;
                ensure!(pairs.len() == 2 * n, "incorrect Criteo probability count");
                predictions.extend(pairs);
            }
            Ok(())
        })?;
        Ok((elapsed, predictions))
    })
}
