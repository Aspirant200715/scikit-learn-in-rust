//! Verify the capture before fitting. Re-run the original causal path using
//! recorded issue times; never replace observed latencies with replay timings.
use super::{
    FEEDS, Feed, Forecast, MAX_MINUTES, Manifest, Poll, Track,
    forecast::{Status, WARMUP},
    read_bounded,
};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, path::Path};

pub(super) fn events(dir: &Path) -> Result<Vec<u8>> {
    read_bounded(&dir.join("events.jsonl"), 4 * 1024 * 1024)
}

pub(super) fn digest(input: &[u8]) -> String {
    Sha256::digest(input)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

#[derive(Serialize, Debug, PartialEq)]
pub(super) struct Quantiles {
    samples: usize,
    p50: u64,
    p95: u64,
    p99: u64,
    max: u64,
}

pub(super) fn quantiles(mut values: Vec<u64>) -> Option<Quantiles> {
    let samples = values.len();
    if samples == 0 {
        return None;
    }
    values.sort_unstable();
    let rank = |pct: usize| values[(samples * pct).div_ceil(100) - 1];
    Some(Quantiles {
        samples,
        p50: rank(50),
        p95: rank(95),
        p99: rank(99),
        max: rank(100),
    })
}

#[derive(Serialize)]
pub(super) struct Summary {
    feed: Feed,
    source: &'static str,
    unit: &'static str,
    scheduled: u32,
    skipped: u32,
    outcomes: BTreeMap<Status, u32>,
    pub accepted: u32,
    reset_gaps: u32,
    late_targets: u32,
    horizon_readings: usize,
    warmup_updates: usize,
    updates: u32,
    scored: usize,
    errors: BTreeMap<&'static str, Errors>,
    lead_ms: Option<Quantiles>,
    source_age_ms: Option<Quantiles>,
    fetch_us: Option<Quantiles>,
    predict_ns: Option<Quantiles>,
    update_ns: Option<Quantiles>,
    process_peak_bytes_at_polls: u64,
}

#[derive(Serialize)]
struct Errors {
    mae: f64,
    rmse: f64,
}

fn matches(actual: Option<Forecast>, saved: Option<Forecast>) -> bool {
    let close = |a: f64, b: f64| (a - b).abs() <= 1e-9;
    match (actual, saved) {
        (None, None) => true,
        (Some(a), Some(b)) => {
            a.predict_ns.is_some() == b.predict_ns.is_some()
                && a.update_ns.is_some() == b.update_ns.is_some()
                && close(a.online, b.online)
                && match (a.frozen, b.frozen) {
                    (Some(x), Some(y)) => close(x, y),
                    (None, None) => true,
                    _ => false,
                }
        }
        _ => false,
    }
}

fn evaluate_feed(feed: Feed, minutes: u32, polls: &[Poll]) -> Result<Summary> {
    let mut track = Track::default();
    let mut outcomes = BTreeMap::new();
    let (mut gaps, mut late) = (0, 0);
    let (mut lead, mut age, mut fetch) = (vec![], vec![], vec![]);
    let (mut predict, mut update) = (vec![], vec![]);
    let (mut absolute, mut squares) = ([0.; 3], [0.; 3]);
    let mut peak = 0;
    for poll in polls.iter().filter(|p| p.feed == feed) {
        let step = track.observe(feed, poll.reading, poll.received_ms, || {
            Ok(poll.forecast.context("missing forecast")?.issued_ms)
        })?;
        ensure!(
            matches(step.forecast, poll.forecast),
            "forecast mismatch for {feed:?} at minute {}",
            poll.minute
        );
        *outcomes.entry(step.status).or_default() += 1;
        peak = peak.max(poll.rss_bytes);
        fetch.push(poll.fetch_us);
        gaps += u32::from(step.reset);
        late += u32::from(step.late);
        if let Some(pred) = poll.forecast {
            age.push((poll.received_ms - poll.reading.unwrap().event_s * 1000) as u64);
            predict.extend(pred.predict_ns);
            update.extend(pred.update_ns);
        }
        if let Some(score) = step.scored {
            lead.push(score.lead_ms);
            for (i, e) in score.errors.into_iter().enumerate() {
                absolute[i] += e.abs();
                squares[i] += e * e;
            }
        }
    }
    let scored = lead.len();
    let mut errors = BTreeMap::new();
    if scored > 0 {
        for (i, name) in ["online", "frozen", "persistence"].into_iter().enumerate() {
            errors.insert(
                name,
                Errors {
                    mae: absolute[i] / scored as f64,
                    rmse: (squares[i] / scored as f64).sqrt(),
                },
            );
        }
    }
    let scheduled = (0..minutes).filter(|&m| feed.due(m)).count() as u32;
    Ok(Summary {
        feed,
        source: feed.url(),
        unit: feed.unit(),
        scheduled,
        skipped: scheduled - fetch.len() as u32,
        outcomes,
        accepted: age.len() as u32,
        reset_gaps: gaps,
        late_targets: late,
        horizon_readings: feed.horizon(),
        warmup_updates: WARMUP,
        updates: update.len() as u32,
        scored,
        errors,
        lead_ms: quantiles(lead),
        source_age_ms: quantiles(age),
        fetch_us: quantiles(fetch),
        predict_ns: quantiles(predict),
        update_ns: quantiles(update),
        process_peak_bytes_at_polls: peak,
    })
}

pub(super) fn evaluate(dir: &Path) -> Result<Vec<Summary>> {
    let meta: Manifest = serde_json::from_slice(&read_bounded(&dir.join("manifest.json"), 8192)?)?;
    ensure!(
        meta.version == 1
            && (1..=MAX_MINUTES).contains(&meta.minutes)
            && meta.start_ms > 0
            && meta.end_ms >= meta.start_ms
            && meta.polls > 0
            && meta.polls <= meta.minutes as usize * FEEDS.len(),
        "invalid stream manifest"
    );
    let bytes = events(dir)?;
    ensure!(digest(&bytes) == meta.sha256, "event log SHA-256 mismatch");
    let mut polls = Vec::new();
    let mut last = None;
    let mut time = meta.start_ms;
    for line in std::str::from_utf8(&bytes)?.lines() {
        ensure!(
            polls.len() < meta.polls && line.len() <= 1024,
            "oversized capture"
        );
        let poll: Poll = serde_json::from_str(line)?;
        let key = (poll.minute, poll.feed as usize);
        ensure!(
            last.is_none_or(|k| k < key)
                && poll.minute < meta.minutes
                && poll.feed.due(poll.minute)
                && poll.received_ms >= time
                && poll.rss_bytes > 0,
            "invalid poll order or metadata"
        );
        last = Some(key);
        time = poll.forecast.map_or(poll.received_ms, |f| f.issued_ms);
        polls.push(poll);
    }
    ensure!(
        time <= meta.end_ms && polls.len() == meta.polls,
        "incomplete capture"
    );
    FEEDS
        .into_iter()
        .map(|f| evaluate_feed(f, meta.minutes, &polls))
        .collect()
}
