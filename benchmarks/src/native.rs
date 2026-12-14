use anyhow::{Context, Error, Result};
use sklearn_bench::{Case, Request, Worker, measure, measure_passes, training_batches};
use sklearn_rust::{
    Matrix,
    cluster::{CentroidInit, KMeans},
    ensemble::RandomForestRegressor,
    linear_model::{
        LogisticRegression, Ridge, RidgeStats, SGDClassifier, SgdLoss, SgdOptions, SgdRate,
    },
    neighbors::{KNeighborsClassifier, KernelDensity},
    preprocessing::StandardScaler,
    tree::DecisionTreeClassifier,
};
use std::time::{Duration, Instant};

fn bench<T, M, O>(
    request: &Request,
    train: T,
    fit: impl Fn(&T) -> sklearn_rust::Result<M>,
    predict: impl Fn(&M, &Matrix) -> sklearn_rust::Result<O>,
    flatten: impl FnOnce(O) -> Vec<f64>,
) -> Result<Worker> {
    let job = &request.job;
    let (fit, model) = measure(job.train, job.repeats, || fit(&train).map_err(Error::msg))?;
    drop(train);
    let test = request.split(false)?.0;
    let (inference, out) = measure(job.test, job.repeats, || {
        predict(&model, &test).map_err(Error::msg)
    })?;
    Ok(Worker {
        fit,
        inference,
        predictions: flatten(out),
        versions: None,
    })
}

fn stream_ridge(request: &Request, rows: usize) -> Result<Worker> {
    let job = &request.job;
    let (fit, model) = measure_passes(job.train, job.repeats, |_| {
        let mut elapsed = Duration::ZERO;
        let mut state: Option<RidgeStats> = None;
        training_batches(request, rows, |x, y| {
            let start = Instant::now();
            match &mut state {
                Some(stats) => stats.partial_fit(&x, &y).map_err(Error::msg)?,
                None => state = Some(RidgeStats::from_batch(&x, &y).map_err(Error::msg)?),
            }
            elapsed += start.elapsed();
            Ok(())
        })?;
        let start = Instant::now();
        let model = state
            .context("no training rows")?
            .solve(1.)
            .map_err(Error::msg)?;
        Ok((elapsed + start.elapsed(), model))
    })?;
    let test = request.split(false)?.0;
    let (inference, out) = measure(job.test, job.repeats, || {
        model.predict(&test).map_err(Error::msg)
    })?;
    Ok(Worker {
        fit,
        inference,
        predictions: out.to_vec(),
        versions: None,
    })
}

pub fn run(request: &Request) -> Result<Worker> {
    if let (Case::Year, Some(rows)) = (request.job.case, request.job.batch_rows) {
        return stream_ridge(request, rows);
    }
    let (x, y) = request.split(true)?;
    match request.job.case {
        Case::Poker => {
            let job = &request.job;
            let y = y.mapv_into_any(|v| v as usize);
            let (fit, tree) = measure(job.train, job.repeats, || {
                DecisionTreeClassifier::new()
                    .with_max_depth(Some(12))
                    .with_random_state(job.seed.into())
                    .fit(&x, &y)
                    .map_err(Error::msg)
            })?;
            drop((x, y));
            let inference = sklearn_bench::predict_batches(
                request,
                "rust",
                std::convert::identity,
                |batch| tree.predict(batch).map_err(Error::msg),
                |labels| {
                    Ok(labels
                        .into_iter()
                        .map(u8::try_from)
                        .collect::<Result<_, _>>()?)
                },
            )?;
            Ok(Worker {
                fit,
                inference,
                predictions: Vec::new(),
                versions: None,
            })
        }
        Case::Ridge | Case::Bike | Case::Year => bench(
            request,
            (x, y),
            |(x, y)| Ridge::new(1.).fit(x, y),
            |m, q| m.predict(q),
            |p| p.to_vec(),
        ),
        Case::Logistic | Case::Adult => bench(
            request,
            (x, y.mapv_into_any(|v| v as usize)),
            |(x, y)| {
                LogisticRegression::new()
                    .with_tol(1e-7)
                    .with_max_iter(if request.job.case == Case::Adult {
                        1000
                    } else {
                        100
                    })
                    .fit(x, y)
            },
            |m, q| m.predict_proba(q),
            |p| p.into_iter().collect(),
        ),
        Case::Digits => bench(
            request,
            (x, y.mapv_into_any(|v| v as usize)),
            |(x, y)| KNeighborsClassifier::new().fit(x, y),
            |m, q| m.predict(q),
            |p| p.mapv(|v| v as f64).to_vec(),
        ),
        Case::Covertype => {
            let classifier = SGDClassifier {
                loss: SgdLoss::LogLoss,
                options: SgdOptions {
                    learning_rate: SgdRate::Constant(0.01),
                    max_iter: 1,
                    average: Some(1),
                    shuffle: false,
                    tol: None,
                    seed: request.job.seed,
                    ..Default::default()
                },
                ..Default::default()
            };
            bench(
                request,
                (x, y.mapv_into_any(|v| v as usize)),
                |(x, y)| classifier.fit(x, y),
                |m, q| m.predict(q),
                |p| p.mapv(|v| v as f64).to_vec(),
            )
        }
        Case::Kmeans => {
            let init = CentroidInit::Centers(Case::centers());
            bench(
                request,
                x,
                |x| KMeans::new(4).fit_with_options(x, None, &init, Some(1), 1e-4),
                |m, q| m.predict(q),
                |p| p.mapv(|v| v as f64).to_vec(),
            )
        }
        Case::Scale => bench(
            request,
            x,
            StandardScaler::fit,
            |m, q| m.transform(q),
            |p| p.into_iter().collect(),
        ),
        Case::Kde => bench(
            request,
            x,
            |x| KernelDensity::fit(x, 0.45),
            |m, q| m.score_samples(q),
            |p| p.to_vec(),
        ),
        Case::Forest => bench(
            request,
            (x, y),
            |(x, y)| {
                RandomForestRegressor::new()
                    .with_n_estimators(16)
                    .with_max_depth(Some(10))
                    .with_random_state(request.job.seed.into())
                    .fit(x, y)
            },
            |m, q| m.predict(q),
            |p| p.to_vec(),
        ),
    }
}
