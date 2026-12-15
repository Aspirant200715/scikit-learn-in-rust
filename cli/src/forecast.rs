//! A delayed label belongs to the row that asked the question. Keep that
//! row and its predictions until the answer arrives, even across CSV reads.
use crate::data;
use anyhow::{Context, Error, Result, ensure};
use clap::Args;
use csv::{StringRecord, Writer};
use serde_json::{Value, json};
use sklearn_rust::{
    linear_model::{SGDRegressor, SgdOptions, SgdPenalty, SgdRate, SgdRegressorFit},
    metrics::native::{RegressionMetric, RegressionStats},
};
use std::{
    collections::VecDeque,
    path::{Path, PathBuf},
};
use tempfile::NamedTempFile;

#[derive(Args)]
pub struct Settings {
    /// Headered CSV in observation order. Only the named columns are used.
    input: PathBuf,
    /// Numeric series to predict.
    #[arg(long)]
    target: String,
    /// Positive scale for the current level, chosen before the run.
    #[arg(long)]
    level_scale: f64,
    /// Positive scale for the most recent change.
    #[arg(long)]
    change_scale: f64,
    /// Number of subsequent readings until the answer, not clock time.
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..=10000))]
    steps: u32,
    /// Freeze a reference model after this many updates.
    #[arg(long, default_value_t = 12, value_parser = clap::value_parser!(u32).range(1..))]
    warmup: u32,
    /// Constant SGD learning rate in (0, 0.5].
    #[arg(long, default_value_t = 0.05)]
    eta: f64,
    /// Optional strictly increasing integer time column.
    #[arg(long)]
    time: Option<String>,
    /// Forecast issue clock, in the same units as --time. Require positive lead.
    #[arg(long, requires = "time")]
    issued: Option<String>,
    /// Clear pending forecasts on larger gaps, in the time column's units.
    #[arg(long, requires = "time", value_parser = clap::value_parser!(u64).range(1..))]
    max_gap: Option<u64>,
    /// For regular samples, reset on any time increment other than this one.
    #[arg(long, requires = "time", conflicts_with = "max_gap", value_parser = clap::value_parser!(u64).range(1..))]
    interval: Option<u64>,
    /// Write answered forecasts, including warm-up, to a new CSV.
    #[arg(long)]
    trace: Option<PathBuf>,
}

struct Issue {
    row: usize,
    issued: Option<i64>,
    features: [f64; 2],
    online: f64,
    frozen: Option<f64>,
    persistence: f64,
}

#[derive(Default)]
struct Forecasts {
    model: Option<SgdRegressorFit>,
    frozen: Option<SgdRegressorFit>,
    pending: VecDeque<Issue>,
    errors: [RegressionStats; 3],
    discarded: usize,
    nonpositive_lead: usize,
}

impl Forecasts {
    fn learn(&mut self, cfg: &Settings, issue: Issue, observed: f64) -> Result<()> {
        if let Some(frozen) = issue.frozen {
            let saved = [issue.online, frozen, issue.persistence];
            for (stats, forecast) in self.errors.iter_mut().zip(saved) {
                stats
                    .partial_fit_one(observed, forecast)
                    .map_err(Error::msg)?;
            }
        }
        let change = observed - issue.persistence;
        if let Some(model) = &mut self.model {
            model
                .partial_fit_one(&issue.features, change)
                .map_err(Error::msg)?;
        } else {
            let options = SgdOptions {
                learning_rate: SgdRate::Constant(cfg.eta),
                penalty: SgdPenalty::None,
                shuffle: false,
                ..Default::default()
            };
            let learner = SGDRegressor {
                options,
                ..Default::default()
            };
            self.model = Some(
                learner
                    .partial_fit_one(&issue.features, change)
                    .map_err(Error::msg)?,
            );
        }
        if self.updates() == cfg.warmup as usize {
            self.frozen = self.model.clone();
        }
        Ok(())
    }

    fn updates(&self) -> usize {
        self.model.as_ref().map_or(0, SgdRegressorFit::samples_seen)
    }

    fn issue(
        &mut self,
        cfg: &Settings,
        row: usize,
        level: f64,
        change: f64,
        issued: Option<i64>,
    ) -> Result<()> {
        let features = [
            (level / cfg.level_scale).clamp(-1., 1.),
            (change / cfg.change_scale).clamp(-1., 1.),
        ];
        let predict = |model: &SgdRegressorFit| -> Result<f64> {
            let forecast = level + model.predict_one(&features).map_err(Error::msg)?;
            ensure!(
                forecast.is_finite(),
                "prediction overflow; rescale the series"
            );
            Ok(forecast)
        };
        self.pending.push_back(Issue {
            row,
            issued,
            features,
            online: self.model.as_ref().map_or(Ok(level), predict)?,
            frozen: self.frozen.as_ref().map(predict).transpose()?,
            persistence: level,
        });
        Ok(())
    }

    fn report(&self, cfg: &Settings) -> Result<Value> {
        let last = self.pending.back().context("CSV has no data rows")?;
        let scored = self.errors[0].count();
        let mut scores = Value::Null;
        if scored > 0 {
            for (name, stats) in ["online", "frozen", "persistence"]
                .into_iter()
                .zip(&self.errors)
            {
                scores[name] = json!({
                    "mae":stats.score(RegressionMetric::Mae).map_err(Error::msg)?,
                    "rmse":stats.score(RegressionMetric::Rmse).map_err(Error::msg)?,
                });
            }
        }
        Ok(json!({
            "target":cfg.target, "time":cfg.time, "issued":cfg.issued,
            "max_gap":cfg.max_gap, "interval":cfg.interval, "steps":cfg.steps,
            "level_scale":cfg.level_scale, "change_scale":cfg.change_scale,
            "eta":cfg.eta, "warmup_updates":cfg.warmup,
            "rows":last.row, "updates":self.updates(), "scored":scored,
            "warmup":self.updates() - scored, "pending":self.pending.len(), "discarded":self.discarded,
            "nonpositive_lead":self.nonpositive_lead,
            "scores":scores,
            "latest":{"issue_row":last.row, "target_row":last.row + cfg.steps as usize,
                "online":last.online, "frozen":last.frozen, "persistence":last.persistence}
        }))
    }
}

fn trace(path: &Path) -> Result<Writer<NamedTempFile>> {
    ensure!(!path.try_exists()?, "choose a new trace file");
    let tmp = NamedTempFile::new_in(path.parent().unwrap_or(Path::new(".")))?;
    let mut writer = Writer::from_writer(tmp);
    writer.write_record([
        "issue_row",
        "answer_row",
        "observed",
        "online",
        "frozen",
        "persistence",
    ])?;
    Ok(writer)
}

pub fn run(cfg: Settings) -> Result<()> {
    ensure!(cfg.eta > 0. && cfg.eta <= 0.5, "--eta must be in (0, 0.5]");
    ensure!(
        [cfg.level_scale, cfg.change_scale]
            .iter()
            .all(|s| s.is_finite() && *s > 0.),
        "both scales must be finite and positive"
    );
    let mut reader = data::reader(&cfg.input)?;
    let columns = data::columns(reader.headers()?)?;
    let column = |name: &str| {
        columns
            .get(name)
            .copied()
            .with_context(|| format!("missing column {name:?}"))
    };
    let target = column(&cfg.target)?;
    let time = cfg.time.as_deref().map(column).transpose()?;
    let issued = cfg.issued.as_deref().map(column).transpose()?;
    ensure!(
        time != Some(target) && issued != Some(target) && (issued.is_none() || issued != time),
        "--time, --issued and --target must be different columns"
    );
    let mut trace = cfg.trace.as_deref().map(trace).transpose()?;
    let mut series = Forecasts::default();
    let (mut row, mut previous_time) = (0, None);
    let mut record = StringRecord::new();
    while reader.read_record(&mut record)? {
        row += 1;
        let level = data::number(&record[target])
            .with_context(|| format!("expected a finite value at record {row}"))?;
        let clock = |t: usize| {
            record[t]
                .parse::<i64>()
                .with_context(|| format!("expected integer time at record {row}"))
        };
        let event = time.map(clock).transpose()?;
        let issue = issued.map(clock).transpose()?;
        if let Some(now) = event {
            if let Some(at) = issue {
                ensure!(at >= now, "issue precedes measurement at record {row}");
                ensure!(
                    series
                        .pending
                        .back()
                        .and_then(|p| p.issued)
                        .is_none_or(|last| at >= last),
                    "issue time went backwards at record {row}"
                );
            }
            if let Some(last) = previous_time {
                ensure!(now > last, "time did not increase at record {row}");
                let elapsed = now.abs_diff(last);
                if cfg.max_gap.is_some_and(|gap| elapsed > gap)
                    || cfg.interval.is_some_and(|tick| elapsed != tick)
                {
                    series.discarded += series.pending.len();
                    series.pending.clear();
                }
            }
            previous_time = Some(now);
        }
        // The most recent reading supplies the change feature, even when
        // the label arriving now belongs to a much earlier forecast.
        let change = series.pending.back().map_or(0., |p| level - p.persistence);
        ensure!(change.is_finite(), "change overflow at record {row}");
        if series.pending.len() == cfg.steps as usize {
            let p = series.pending.pop_front().unwrap();
            if p.issued.zip(event).is_some_and(|(start, end)| end <= start) {
                // A late reading still supplies features for the new question.
                // It cannot answer an earlier one with zero or negative lead.
                series.nonpositive_lead += 1;
            } else {
                if let Some(writer) = &mut trace {
                    writer.serialize((p.row, row, level, p.online, p.frozen, p.persistence))?;
                }
                series
                    .learn(&cfg, p, level)
                    .with_context(|| format!("learning at record {row}"))?;
            }
        }
        series.issue(&cfg, row, level, change, issue)?;
    }
    let result = series.report(&cfg)?;
    if let (Some(writer), Some(path)) = (trace, &cfg.trace) {
        writer.into_inner()?.persist_noclobber(path)?;
    }
    println!("{result}");
    Ok(())
}
