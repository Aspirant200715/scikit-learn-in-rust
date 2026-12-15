//! Replay the original one-step questions in issue order. The additional
//! predictor needs one bit per answer. Retain the scored rows separately
//! for the offline ranking metric, issue blocks and teaching archive.
use super::{
    Counts, Feed, Issue, Outcome, RATE, WARMUP,
    paired::{Block, Paired},
};
use crate::streams::write_new;
use anyhow::{Error, Result, ensure};
use serde::Serialize;
use sklearn_rust::{
    Labels, Vector,
    metrics::native::{average_precision_score, binary_log_loss, brier_score_loss},
};
use std::{collections::BTreeMap, path::Path};

pub(in crate::streams) const FROM: u32 = 420;
const WINDOW: usize = u32::BITS as usize;

#[derive(Serialize)]
pub(in crate::streams) struct Report {
    events_sha256: String,
    minutes: u32,
    from_minute: u32,
    eta: f64,
    warmup_updates: usize,
    window: usize,
    feeds: BTreeMap<Feed, Comparison>,
}

#[derive(Serialize)]
struct Comparison {
    later: Counts,
    scores: Option<Scores>,
    blocks: Vec<Block>,
    forecasts: Vec<Question>,
}

#[derive(Serialize)]
struct Question {
    #[serde(flatten)]
    issue: Issue,
    last_answer_ms: Option<i64>,
    recent_answers: usize,
    // The least significant bit is the newest eligible answer at issue.
    recent_bits: u32,
    recent_changes: u32,
    recent: f64,
    recent_loss: Option<f64>,
    scored: bool,
}

#[derive(Serialize)]
struct Scores {
    changes: usize,
    prevalence: f64,
    mean_brier_delta: f64,
    recent: Metrics,
    frequency: Metrics,
    online: Metrics,
}

#[derive(Serialize)]
struct Metrics {
    brier: f64,
    log_loss: f64,
    average_precision: Option<f64>,
}

fn scores(questions: &[Question], all: &Block) -> Result<Option<Scores>> {
    let Some(mean_brier_delta) = all.mean_brier_delta else {
        return Ok(None);
    };
    let scored = || questions.iter().filter(|q| q.scored);
    let labels = Labels::from_iter(scored().map(|q| {
        usize::from(matches!(
            q.issue.outcome,
            Outcome::Answered { changed: true, .. }
        ))
    }));
    let metrics = |probability: fn(&Question) -> f64| -> Result<Metrics> {
        let p = Vector::from_iter(scored().map(probability));
        Ok(Metrics {
            brier: brier_score_loss(&labels, &p).map_err(Error::msg)?,
            log_loss: binary_log_loss(&labels, &p).map_err(Error::msg)?,
            // With no changes there is no positive example to rank.
            average_precision: (all.changes > 0)
                .then(|| average_precision_score(&labels, &p))
                .transpose()
                .map_err(Error::msg)?,
        })
    };
    Ok(Some(Scores {
        changes: all.changes,
        prevalence: all.changes as f64 / all.scored as f64,
        mean_brier_delta,
        recent: metrics(|q| q.recent)?,
        frequency: metrics(|q| q.issue.frequency)?,
        online: metrics(|q| q.issue.online)?,
    }))
}

fn assess(issues: impl IntoIterator<Item = Issue>, from: u32, minutes: u32) -> Result<Comparison> {
    let mut forecasts = vec![];
    let mut paired = Paired::new(from, minutes);
    let mut last_answer_ms = None;
    let mut history = 0_u32;
    for issue in issues {
        ensure!(
            last_answer_ms.is_none_or(|at| at <= issue.issued_ms),
            "answer received after next issue"
        );
        let recent_answers = issue.answers.min(WINDOW);
        let recent_bits = history;
        let recent_changes = recent_bits.count_ones();
        let recent = (f64::from(recent_changes) + 1.) / (recent_answers + 2) as f64;
        let outcome = issue.answer();
        if issue.issue_minute >= from {
            let (recent_loss, scored) = paired.record(&issue, recent, issue.frequency);
            forecasts.push(Question {
                issue,
                last_answer_ms,
                recent_answers,
                recent_bits,
                recent_changes,
                recent,
                recent_loss,
                scored,
            });
        }
        if let Some((changed, received_ms)) = outcome {
            // A shift drops the oldest bit once full. A gap or a late
            // measurement contributes no bit, even a zero.
            history = (history << 1) | u32::from(changed);
            last_answer_ms = Some(received_ms);
        }
    }
    let (later, all, blocks) = paired.finish();
    let scores = scores(&forecasts, &all)?;
    Ok(Comparison {
        later,
        scores,
        blocks,
        forecasts,
    })
}

impl Report {
    pub(super) fn predictions(&self, feed: Feed) -> impl ExactSizeIterator<Item = (Issue, f64)> {
        self.feeds[&feed]
            .forecasts
            .iter()
            .map(|q| (q.issue, q.recent))
    }
}

pub(in crate::streams) fn evaluate(original: &super::Report, from: u32) -> Result<Report> {
    ensure!(
        original.minutes > from,
        "need observations after minute {from}"
    );
    let mut feeds = BTreeMap::new();
    for (&feed, run) in &original.feeds {
        feeds.insert(feed, assess(run.history(), from, original.minutes)?);
    }
    Ok(Report {
        events_sha256: original.events_sha256.clone(),
        minutes: original.minutes,
        from_minute: from,
        eta: RATE,
        warmup_updates: WARMUP,
        window: WINDOW,
        feeds,
    })
}

pub(in crate::streams) fn run(dir: &Path, from: u32, output: Option<&Path>) -> Result<()> {
    let original = super::evaluate(&super::Snapshot::open(dir)?, from)?;
    let report = evaluate(&original, from)?;
    println!(
        "Change forecasts from minute {from} · last {WINDOW} eligible answers vs all earlier answers"
    );
    let show = |v: Option<f64>| v.map_or_else(|| "—".into(), |x| format!("{x:.6}"));
    for (feed, q) in &report.feeds {
        let c = &q.later;
        println!(
            "\n{feed:?} · {}/{} scored · {} warm-up · {} gap · {} nonpositive lead · {} pending",
            c.scored, c.issued, c.warmup, c.gap, c.nonpositive_lead, c.pending
        );
        println!("Issue minutes      n   changes    Δ Brier");
        for b in &q.blocks {
            println!(
                "{:>4}–{:<4} {:>10} {:>8} {:>11}",
                b.from_minute,
                b.until_minute - 1,
                b.scored,
                b.changes,
                show(b.mean_brier_delta)
            );
        }
        let Some(s) = &q.scores else {
            println!("No scores yet.");
            continue;
        };
        println!(
            "{} changes ({:.2}%) · paired Brier Δ {:+.6} (recent − full history)",
            s.changes,
            100. * s.prevalence,
            s.mean_brier_delta
        );
        println!("                  Brier  Log loss (nats)  Average precision");
        for (name, m) in [
            ("Recent", &s.recent),
            ("Full history", &s.frequency),
            ("Online SGD", &s.online),
        ] {
            println!(
                "{name:<13}{:>10.6}{:>17.6}{:>19}",
                m.brier,
                m.log_loss,
                show(m.average_precision)
            );
        }
    }
    if let Some(file) = output {
        write_new(file, &report)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::streams::{Reading, replay::Observation};

    fn row(i: u32, value: f64) -> Observation {
        let event_s = i64::from(i) * 60;
        let received_ms = event_s * 1000 + 5;
        Observation {
            minute: i,
            reading: Reading { event_s, value },
            received_ms,
            issued_ms: received_ms,
        }
    }

    fn study(rows: Vec<Observation>, from: u32) -> Result<Comparison> {
        let minutes = rows.last().unwrap().minute + 1;
        let run = super::super::replay(Feed::Bikes, rows.into_iter(), 0)?;
        assess(run.forecasts, from, minutes)
    }

    #[test]
    fn oldest_bit_leaves_only_after_the_answer_and_future_cannot_change_a_probability() -> Result<()>
    {
        let rows: Vec<_> = (0..=32).map(|i| row(i, f64::from(i > 0))).collect();
        let open = study(rows.clone(), 32)?;
        assert_eq!(open.later.pending, 1);
        assert!(open.scores.is_none() && open.blocks[0].mean_brier_delta.is_none());
        for value in [1., 2.] {
            let mut input = rows.clone();
            input.push(row(33, value));
            let result = study(input, 32)?;
            let a = &result.forecasts[0];
            assert_eq!(a.recent, open.forecasts[0].recent);
            assert_eq!(a.recent, 2. / 34.);
            assert_eq!(a.recent_bits, 1 << 31);
            assert_eq!(a.last_answer_ms, Some(rows[32].received_ms));
            let b = &result.forecasts[1];
            assert_eq!(b.recent_bits, u32::from(value == 2.));
            assert_eq!(
                (b.recent_answers, b.recent_changes),
                (32, u32::from(value == 2.))
            );
            assert_eq!(b.issue.answers, 33);
            let metrics = result.scores.unwrap().recent;
            assert_eq!(metrics.average_precision, (value == 2.).then_some(1.));
            assert_eq!(metrics.brier, a.recent_loss.unwrap());
        }
        Ok(())
    }

    #[test]
    fn skipped_questions_leave_the_prior_intact_and_blocks_follow_the_issue() -> Result<()> {
        let mut rows: Vec<_> = (0..=30).map(|i| row(i, i as f64)).collect();
        rows[30].issued_ms = 31 * 60_000;
        rows.extend([row(31, 30.), row(35, 30.), row(36, 30.)]);
        let q = study(rows, 0)?;
        assert_eq!(
            (q.later.gap, q.later.nonpositive_lead, q.later.warmup),
            (1, 1, 12)
        );
        for issue in &q.forecasts[30..=32] {
            assert_eq!(issue.recent, 31. / 32.);
            assert_eq!(issue.last_answer_ms, Some(30 * 60_000 + 5));
        }
        assert_eq!((q.blocks[0].scored, q.blocks[0].changes), (18, 18));
        assert_eq!((q.blocks[1].scored, q.blocks[1].changes), (1, 0));
        assert_eq!(q.scores.unwrap().mean_brier_delta, 0.);
        Ok(())
    }
}
