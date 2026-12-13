//! Native CSV training and inference; no interpreter or external processes.
use anyhow::{Result, ensure};
use clap::{Parser, Subcommand, ValueEnum};
use data::Data;
use model::{Checkpoint, Model};
use serde_json::json;
use std::{io, path::PathBuf};

mod data;
mod model;

#[derive(Parser)]
#[command(
    name = "sklearn-rust",
    version,
    about = "Train and evaluate Rust models on headered CSV files"
)]
struct Args {
    #[command(subcommand)]
    action: Action,
    /// Maximum number of rows held in a batch.
    #[arg(long,global=true,default_value_t=8192,value_parser=clap::value_parser!(u32).range(1..))]
    batch_size: u32,
}

#[derive(Clone, Copy, ValueEnum, PartialEq)]
enum Algorithm {
    Ridge,
    GaussianNb,
    #[value(name = "mini-batch-kmeans")]
    MiniBatchKMeans,
}

#[derive(Subcommand)]
enum Action {
    /// Fit a new model. The checkpoint path must not already exist.
    Fit {
        algorithm: Algorithm,
        input: PathBuf,
        checkpoint: PathBuf,
        /// Target column for ridge and Gaussian NB. Omit for clustering.
        #[arg(long)]
        target: Option<String>,
        /// Positive ridge penalty (default 1).
        #[arg(long)]
        alpha: Option<f64>,
        /// Cluster count for mini-batch-kmeans (default 8).
        #[arg(long,value_parser=clap::value_parser!(u32).range(1..))]
        clusters: Option<u32>,
        /// Initialization and reassignment seed for clustering (default 0).
        #[arg(long)]
        seed: Option<u32>,
    },
    /// Train on more rows, atomically replacing the checkpoint on success.
    Update { checkpoint: PathBuf, input: PathBuf },
    /// Write predictions to stdout as CSV, in input order.
    Predict {
        checkpoint: PathBuf,
        input: PathBuf,
        /// Write one probability column per class (Gaussian NB only).
        #[arg(long)]
        proba: bool,
    },
    /// Evaluate CSV rows and write metrics as JSON. Clustering needs no labels.
    Score { checkpoint: PathBuf, input: PathBuf },
    /// Show fitted feature order, target, row count and model settings.
    Inspect { checkpoint: PathBuf },
}

#[derive(Default)]
struct RegressionScore {
    n: usize,
    mean: f64,
    m2: f64,
    absolute: f64,
    squared: f64,
}
impl RegressionScore {
    fn push(&mut self, y: f64, p: f64) {
        self.n += 1;
        let d = y - self.mean;
        self.mean += d / self.n as f64;
        self.m2 += d * (y - self.mean);
        self.absolute += (p - y).abs();
        self.squared += (p - y).powi(2);
    }
    fn report(&self) -> Result<()> {
        ensure!(
            self.m2.is_finite() && self.squared.is_finite(),
            "score overflow; rescale targets"
        );
        let n = self.n as f64;
        let r2 = (self.n >= 2).then(|| {
            if self.m2 == 0. {
                f64::from(self.squared == 0.)
            } else {
                1. - self.squared / self.m2
            }
        });
        ensure!(
            r2.is_none_or(f64::is_finite),
            "R² overflow; rescale targets"
        );
        println!(
            "{}",
            json!({"rows":self.n,"mae":self.absolute/n,"rmse":(self.squared/n).sqrt(),"r2":r2})
        );
        Ok(())
    }
}

fn evaluate(ckpt: Checkpoint, mut data: Data, score: bool, proba: bool) -> Result<()> {
    let mut csv = csv::Writer::from_writer(io::stdout().lock());
    match ckpt.model {
        Model::Ridge { alpha, stats } => {
            ensure!(!proba, "--proba requires a classifier");
            let fit = stats.solve(alpha).map_err(anyhow::Error::msg)?;
            if !score {
                csv.write_record(["prediction"])?;
            }
            let mut errors = RegressionScore::default();
            while let Some(batch) = data.next_batch()? {
                let predicted = fit.predict(&batch.x).map_err(anyhow::Error::msg)?;
                ensure!(
                    predicted.iter().all(|v| v.is_finite()),
                    "prediction overflow"
                );
                if score {
                    for (y, p) in batch.numeric()?.into_iter().zip(predicted) {
                        errors.push(y, p);
                    }
                } else {
                    for p in predicted {
                        csv.serialize((p,))?;
                    }
                }
            }
            if score {
                errors.report()?;
            }
        }
        Model::GaussianNb { classes, stats } => {
            if proba {
                csv.write_record(classes.iter().map(|s| format!("p:{s}")))?;
            } else if !score {
                csv.write_record(["prediction"])?;
            }
            let (mut correct, mut n) = (0usize, 0usize);
            while let Some(batch) = data.next_batch()? {
                if proba {
                    let p = stats.predict_proba(&batch.x).map_err(anyhow::Error::msg)?;
                    for row in p.rows() {
                        csv.serialize(row.as_slice().unwrap())?;
                    }
                    continue;
                }
                let ids = stats.predict(&batch.x).map_err(anyhow::Error::msg)?;
                for (i, &id) in ids.iter().enumerate() {
                    if score {
                        correct += usize::from(classes[id] == batch.targets[i]);
                        n += 1;
                    } else {
                        csv.write_record([&classes[id]])?;
                    }
                }
            }
            if score {
                println!("{}", json!({"rows":n,"accuracy":correct as f64 / n as f64}));
            }
        }
        Model::MiniBatchKMeans { stats } => {
            ensure!(!proba, "--proba requires a classifier");
            let (mut rows, mut inertia) = (0usize, 0.);
            if !score {
                csv.write_record(["cluster"])?;
            }
            while let Some(batch) = data.next_batch()? {
                if score {
                    rows += batch.x.nrows();
                    inertia -= stats.score(&batch.x).map_err(anyhow::Error::msg)?;
                } else {
                    for id in stats.predict(&batch.x).map_err(anyhow::Error::msg)? {
                        csv.serialize((id,))?;
                    }
                }
            }
            if score {
                ensure!(inertia.is_finite(), "inertia overflow; rescale features");
                println!(
                    "{}",
                    json!({"rows":rows,"inertia":inertia,"mean_squared_distance":inertia/rows as f64})
                );
            }
        }
    }
    csv.flush()?;
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    let size = args.batch_size as usize;
    match args.action {
        Action::Fit {
            algorithm,
            input,
            checkpoint,
            target,
            alpha,
            clusters,
            seed,
        } => {
            if algorithm == Algorithm::MiniBatchKMeans {
                ensure!(
                    target.is_none(),
                    "omit --target for unsupervised clustering"
                );
            } else {
                ensure!(
                    target.is_some(),
                    "--target is required for supervised training"
                );
                ensure!(
                    clusters.is_none() && seed.is_none(),
                    "--clusters and --seed require mini-batch-kmeans"
                );
            }
            ensure!(
                alpha.is_none() || algorithm == Algorithm::Ridge,
                "--alpha is only valid for ridge"
            );
            let mut data = Data::open(&input, target.as_deref(), None, true, size)?;
            Checkpoint::fit(&mut data, target, algorithm, alpha, clusters, seed)?
                .save(&checkpoint, false)
        }
        Action::Update { checkpoint, input } => {
            let mut model = Checkpoint::load(&checkpoint)?;
            let mut data = Data::open(
                &input,
                model.target.as_deref(),
                Some(&model.features),
                true,
                size,
            )?;
            model.update(&mut data)?;
            model.save(&checkpoint, true)
        }
        Action::Predict {
            checkpoint,
            input,
            proba,
        } => run(checkpoint, input, size, false, proba),
        Action::Score { checkpoint, input } => run(checkpoint, input, size, true, false),
        Action::Inspect { checkpoint } => {
            println!("{}", Checkpoint::load(&checkpoint)?.summary());
            Ok(())
        }
    }
}

fn run(path: PathBuf, input: PathBuf, size: usize, score: bool, proba: bool) -> Result<()> {
    let ckpt = Checkpoint::load(&path)?;
    let data = Data::open(
        &input,
        ckpt.target.as_deref(),
        Some(&ckpt.features),
        score,
        size,
    )?;
    evaluate(ckpt, data, score, proba)
}
