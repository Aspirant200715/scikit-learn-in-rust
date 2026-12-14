//! A separate Rust executable embeds CPython and calls upstream scikit-learn.
//! Transferring ownership to NumPy and extracting predictions are outside both clocks.
use anyhow::{Result, ensure};
use numpy::IntoPyArray;
use pyo3::{
    prelude::*,
    types::{PyDict, PyTuple},
};
use sklearn_bench::{Case, Job, Worker, interpreter, measure, packages};
use std::{env, io};

fn run(py: Python<'_>, job: &Job) -> Result<Worker> {
    // Joblib's threaded forest can start a multiprocessing resource tracker.
    // Embedded CPython otherwise tries to launch this Rust worker as Python.
    py.import("sys")?
        .setattr("executable", env::current_dir()?.join(interpreter()))?;
    let version =
        |module: &str| -> PyResult<String> { py.import(module)?.getattr("__version__")?.extract() };
    let sklearn = version("sklearn")?;
    ensure!(sklearn == "1.10.0", "unexpected scikit-learn {sklearn}");
    let versions = format!(
        "CPython {} · scikit-learn {sklearn} · NumPy {} · SciPy {}",
        py.import("platform")?
            .call_method0("python_version")?
            .extract::<String>()?,
        version("numpy")?,
        version("scipy")?
    );
    let kwargs = PyDict::new(py);
    let module = match job.case {
        Case::Ridge => {
            kwargs.set_item("alpha", 1.)?;
            "linear_model"
        }
        Case::Logistic => {
            kwargs.set_item("tol", 1e-7)?;
            "linear_model"
        }
        Case::Digits => "neighbors",
        Case::Kmeans => {
            kwargs.set_item("n_clusters", 4)?;
            kwargs.set_item("init", Case::centers().into_pyarray(py))?;
            kwargs.set_item("n_init", 1)?;
            "cluster"
        }
        Case::Scale => "preprocessing",
        Case::Kde => {
            kwargs.set_item("bandwidth", 0.45)?;
            "neighbors"
        }
        Case::Forest => {
            kwargs.set_item("n_estimators", 16)?;
            kwargs.set_item("max_depth", 10)?;
            kwargs.set_item("random_state", job.seed)?;
            kwargs.set_item("n_jobs", job.threads)?;
            "ensemble"
        }
    };
    let class = py
        .import(format!("sklearn.{module}"))?
        .getattr(job.case.spec().1)?;
    let (x, y) = job.split(true, packages())?;
    let mut inputs = vec![x.into_pyarray(py).into_any()];
    match job.case {
        Case::Digits | Case::Logistic => {
            inputs.push(y.mapv_into_any(|v| v as usize).into_pyarray(py).into_any())
        }
        Case::Ridge | Case::Forest => inputs.push(y.into_pyarray(py).into_any()),
        _ => {}
    }
    let inputs = PyTuple::new(py, inputs)?;
    let (fit, model) = measure(job.train, job.repeats, || {
        Ok(class
            .call((), Some(&kwargs))?
            .call_method1("fit", &inputs)?)
    })?;
    drop(inputs);
    let test = job.split(false, packages())?.0.into_pyarray(py);
    let method = match job.case {
        Case::Scale => "transform",
        Case::Kde => "score_samples",
        Case::Logistic => "predict_proba",
        _ => "predict",
    };
    let (inference, out) = measure(job.test, job.repeats, || {
        Ok(model.call_method1(method, (&test,))?)
    })?;
    let predictions = out
        .call_method0("ravel")?
        .call_method0("tolist")?
        .extract()?;
    Ok(Worker {
        fit,
        inference,
        predictions,
        versions: Some(versions),
    })
}

fn main() -> Result<()> {
    let job = serde_json::from_reader(io::stdin())?;
    Python::initialize();
    let output = Python::attach(|py| run(py, &job))?;
    serde_json::to_writer(io::stdout().lock(), &output)?;
    Ok(())
}
