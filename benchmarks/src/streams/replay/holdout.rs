//! Select on labels already received at the split. A forecast waiting for
//! its label at that instant may still train the model, but cannot be used
//! to judge the decision we just made.
use super::{Errors, FEEDS, Feed, Point, Poll, RATE, development_input, evaluate_feed};
use crate::streams::{bench, write_new};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use std::{collections::BTreeMap, path::Path};

const FAST: f64 = 0.1;

#[derive(Serialize)]
pub(in crate::streams) struct Report {
    events_sha256: String,
    minutes: u32,
    prefix_minutes: u32,
    cutoff_ms: i64,
    feeds: BTreeMap<Feed, ResultByFeed>,
}

#[derive(Serialize)]
struct ResultByFeed {
    unit: &'static str,
    prefix_targets: usize,
    prefix_mae: [Option<f64>; 2],
    rates: [f64; 2],
    selected_eta: f64,
    crossing_targets: usize,
    later_targets: usize,
    later: Option<Scores>,
}

#[derive(Serialize)]
struct Scores {
    online: [Errors; 2],
    frozen: [Errors; 2],
    persistence: Errors,
}

fn errors(rows: &[Point], predict: fn(&Point) -> f64) -> Errors {
    let (mut absolute, mut squares) = (0., 0.);
    for p in rows {
        let e = predict(p) - p.observed;
        absolute += e.abs();
        squares += e * e;
    }
    Errors {
        mae: absolute / rows.len() as f64,
        rmse: (squares / rows.len() as f64).sqrt(),
    }
}

fn assess(
    feed: Feed,
    minutes: u32,
    polls: &[Poll],
    prefix_minutes: u32,
    prefix: &[Poll],
    cutoff_ms: i64,
) -> Result<ResultByFeed> {
    // This fit cannot see the later observations, even during selection.
    let prefix_mae = |eta| -> Result<_> {
        let scores = evaluate_feed(feed, prefix_minutes, prefix, eta)?;
        Ok((scores.scored, scores.errors.get("online").map(|e| e.mae)))
    };
    let (prefix_targets, default) = prefix_mae(RATE)?;
    let (n, fast) = prefix_mae(FAST)?;
    ensure!(n == prefix_targets, "different prefix labels");
    let selected_eta = if matches!((fast, default), (Some(a), Some(b)) if a < b) {
        FAST
    } else {
        RATE
    };

    // Replay from the beginning to keep the exact state of each learner,
    // including delayed updates and the original frozen snapshot.
    let base = evaluate_feed(feed, minutes, polls, RATE)?.timeline;
    let faster = evaluate_feed(feed, minutes, polls, FAST)?.timeline;
    let key = |p: &Point| {
        (
            p.issued_ms,
            p.event_s,
            p.received_ms,
            p.observed,
            p.persistence,
        )
    };
    ensure!(
        base.iter().map(key).eq(faster.iter().map(key)),
        "different forecast targets"
    );
    let index = base.partition_point(|p| p.issued_ms <= cutoff_ms);
    let crossing_targets = index.checked_sub(prefix_targets).context("invalid split")?;
    let rows = [&base[index..], &faster[index..]];
    let later_targets = rows[0].len();
    let later = (later_targets > 0).then(|| Scores {
        online: rows.map(|r| errors(r, |p| p.online)),
        frozen: rows.map(|r| errors(r, |p| p.frozen)),
        persistence: errors(rows[0], |p| p.persistence),
    });
    Ok(ResultByFeed {
        unit: feed.unit(),
        prefix_targets,
        prefix_mae: [default, fast],
        rates: [RATE, FAST],
        selected_eta,
        crossing_targets,
        later_targets,
        later,
    })
}

fn evaluate(directory: &Path, prefix_minutes: u32) -> Result<Report> {
    let (events_sha256, minutes, polls) = development_input(directory)?;
    ensure!(
        prefix_minutes < minutes,
        "need observations after the prefix"
    );
    let prefix = &polls[..polls.partition_point(|p| p.minute < prefix_minutes)];
    let last = prefix.last().context("empty prefix")?;
    let cutoff_ms = last.forecast.map_or(last.received_ms, |f| f.issued_ms);
    let mut feeds = BTreeMap::new();
    for feed in FEEDS {
        feeds.insert(
            feed,
            assess(feed, minutes, &polls, prefix_minutes, prefix, cutoff_ms)?,
        );
    }
    ensure!(
        feeds.values().any(|q| q.later_targets > 0),
        "no shared targets issued after the prefix"
    );
    Ok(Report {
        events_sha256,
        minutes,
        prefix_minutes,
        cutoff_ms,
        feeds,
    })
}

pub(in crate::streams) fn archive(directory: &Path) -> Result<Report> {
    let bytes = super::events(directory)?;
    let sample = include_bytes!("../../../fixtures/streams.jsonl");
    ensure!(
        bytes.starts_with(sample) && super::digest(sample) == bench::FIXTURE_SHA256,
        "development sample is not the beginning of the archive"
    );
    let result = evaluate(directory, 54)?;
    ensure!(
        result.feeds.values().all(|q| q.later_targets > 0),
        "missing later targets"
    );
    Ok(result)
}

pub(in crate::streams) fn run(
    directory: &Path,
    prefix_minutes: u32,
    output: Option<&Path>,
) -> Result<()> {
    let report = evaluate(directory, prefix_minutes)?;
    println!(
        "Choose the lower MAE over the first {prefix_minutes} minutes. Ties or no scores → η={RATE}."
    );
    println!("Only forecasts issued after the split count below. Both models keep learning.");
    for (feed, q) in &report.feeds {
        println!(
            "\n{feed:?} · {} · {} prefix targets · {} crossing · {} later",
            q.unit, q.prefix_targets, q.crossing_targets, q.later_targets
        );
        if let Some(scores) = &q.later {
            println!("   η     prefix MAE    later MAE   later RMSE  frozen MAE");
            for (i, eta) in q.rates.iter().enumerate() {
                let prefix = q.prefix_mae[i].map_or_else(|| "—".into(), |n| format!("{n:.4}"));
                let selected = if *eta == q.selected_eta {
                    "← selected"
                } else {
                    ""
                };
                println!(
                    "  {eta:.2}   {prefix:>10}   {:>10.4}   {:>10.4}  {:>10.4} {selected}",
                    scores.online[i].mae, scores.online[i].rmse, scores.frozen[i].mae
                );
            }
            println!(
                "  Last reading · MAE {:.4} · RMSE {:.4}",
                scores.persistence.mae, scores.persistence.rmse
            );
        } else {
            println!("  No shared targets yet. Selected η={}", q.selected_eta);
        }
    }
    if let Some(path) = output {
        write_new(path, &report)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn late_labels_can_train_but_not_select_or_inflate_evaluation_counts() -> Result<()> {
        let polls = super::super::tests::fixture()?;
        let eval = |n: usize| {
            assess(
                Feed::Bikes,
                20,
                &polls,
                n as u32,
                &polls[..n],
                polls[n - 1].forecast.unwrap().issued_ms,
            )
        };
        let warm = eval(13)?;
        assert_eq!(
            (
                warm.prefix_targets,
                warm.crossing_targets,
                warm.later_targets
            ),
            (0, 1, 3)
        );
        assert_eq!(warm.selected_eta, RATE);
        let tie = eval(14)?;
        assert_eq!(tie.prefix_mae, [Some(13.); 2]);
        assert_eq!(tie.selected_eta, RATE);
        assert_eq!((tie.crossing_targets, tie.later_targets), (1, 2));
        let scores = tie.later.unwrap();
        assert_eq!(scores.persistence.mae, 0.);
        assert_ne!(scores.online[0].mae, 0.);
        assert_ne!(scores.online[0].mae, scores.online[1].mae);
        Ok(())
    }
}
