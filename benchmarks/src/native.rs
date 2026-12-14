use anyhow::{Error, Result};
use sklearn_bench::{Case, Job, Worker, measure, packages};
use sklearn_rust::{
    Matrix,
    cluster::{CentroidInit, KMeans},
    ensemble::RandomForestRegressor,
    linear_model::{LogisticRegression, Ridge},
    neighbors::{KNeighborsClassifier, KernelDensity},
    preprocessing::StandardScaler,
};

fn bench<T, M, O>(
    job: &Job,
    train: T,
    fit: impl Fn(&T) -> sklearn_rust::Result<M>,
    predict: impl Fn(&M, &Matrix) -> sklearn_rust::Result<O>,
    flatten: impl FnOnce(O) -> Vec<f64>,
) -> Result<Worker> {
    let (fit, model) = measure(job.train, job.repeats, || fit(&train).map_err(Error::msg))?;
    drop(train);
    let test = job.split(false, packages())?.0;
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

pub fn run(job: &Job) -> Result<Worker> {
    let (x, y) = job.split(true, packages())?;
    match job.case {
        Case::Ridge => bench(
            job,
            (x, y),
            |(x, y)| Ridge::new(1.).fit(x, y),
            |m, q| m.predict(q),
            |p| p.to_vec(),
        ),
        Case::Logistic => bench(
            job,
            (x, y.mapv_into_any(|v| v as usize)),
            |(x, y)| LogisticRegression::new().with_tol(1e-7).fit(x, y),
            |m, q| m.predict_proba(q),
            |p| p.into_iter().collect(),
        ),
        Case::Digits => bench(
            job,
            (x, y.mapv_into_any(|v| v as usize)),
            |(x, y)| KNeighborsClassifier::new().fit(x, y),
            |m, q| m.predict(q),
            |p| p.mapv(|v| v as f64).to_vec(),
        ),
        Case::Kmeans => {
            let init = CentroidInit::Centers(Case::centers());
            bench(
                job,
                x,
                |x| KMeans::new(4).fit_with_options(x, None, &init, Some(1), 1e-4),
                |m, q| m.predict(q),
                |p| p.mapv(|v| v as f64).to_vec(),
            )
        }
        Case::Scale => bench(
            job,
            x,
            StandardScaler::fit,
            |m, q| m.transform(q),
            |p| p.into_iter().collect(),
        ),
        Case::Kde => bench(
            job,
            x,
            |x| KernelDensity::fit(x, 0.45),
            |m, q| m.score_samples(q),
            |p| p.to_vec(),
        ),
        Case::Forest => bench(
            job,
            (x, y),
            |(x, y)| {
                RandomForestRegressor::new()
                    .with_n_estimators(16)
                    .with_max_depth(Some(10))
                    .with_random_state(job.seed.into())
                    .fit(x, y)
            },
            |m, q| m.predict(q),
            |p| p.to_vec(),
        ),
    }
}
