use crate::{Phase, Request, measure_passes};
use anyhow::{Context, Result, ensure};
use sklearn_rust::{Matrix, Vector};
use std::{
    fs::File,
    hint::black_box,
    io::{Read, Seek, SeekFrom, Write},
    time::{Duration, Instant},
};

pub const BATCH_ROWS: usize = 8192;

/// Read the row-major design and its trailing targets with independent cursors.
pub fn training_batches(
    request: &Request,
    rows: usize,
    mut update: impl FnMut(Matrix, Vector) -> Result<()>,
) -> Result<()> {
    ensure!(rows > 0, "empty training batch");
    let job = &request.job;
    let path = request
        .prepared
        .as_ref()
        .context("missing prepared inputs")?
        .join("train");
    let mut features = File::open(&path)?;
    let mut labels = File::open(&path)?;
    labels.seek(SeekFrom::Start(job.train as u64 * job.features as u64 * 8))?;
    for offset in (0..job.train).step_by(rows) {
        let n = rows.min(job.train - offset);
        let mut x = Matrix::zeros((n, job.features));
        let mut y = Vector::zeros(n);
        features.read_exact(bytemuck::cast_slice_mut(x.as_slice_mut().unwrap()))?;
        labels.read_exact(bytemuck::cast_slice_mut(y.as_slice_mut().unwrap()))?;
        update(x, y)?;
    }
    ensure!(labels.read(&mut [0])? == 0, "extra training labels");
    Ok(())
}

/// Score byte-sized class labels one batch at a time. The coordinator reads
/// each engine's final output file in lockstep with the held-out labels.
pub fn predict_batches<I, O>(
    request: &Request,
    engine: &str,
    convert: impl Fn(Matrix) -> I,
    predict: impl Fn(&I) -> Result<O>,
    extract: impl Fn(O) -> Result<Vec<u8>>,
) -> Result<Phase> {
    let job = &request.job;
    let dir = request
        .prepared
        .as_ref()
        .context("missing prepared inputs")?;
    let (phase, ()) = measure_passes(job.test, job.repeats, |save| {
        let mut input = File::open(dir.join("test"))?;
        let mut output = save.then(|| File::create(dir.join(engine))).transpose()?;
        let mut elapsed = Duration::ZERO;
        for offset in (0..job.test).step_by(BATCH_ROWS) {
            let n = BATCH_ROWS.min(job.test - offset);
            let mut x = Matrix::zeros((n, job.features));
            input.read_exact(bytemuck::cast_slice_mut(x.as_slice_mut().unwrap()))?;
            let batch = convert(x);
            let start = Instant::now();
            let result = black_box(predict(&batch)?);
            elapsed += start.elapsed();
            if let Some(out) = &mut output {
                let labels = extract(result)?;
                ensure!(labels.len() == n, "wrong number of predictions in batch");
                out.write_all(&labels)?;
            }
        }
        ensure!(input.read(&mut [0])? == 0, "extra test rows");
        Ok((elapsed, ()))
    })?;
    Ok(phase)
}
