//! Hold the release binary, inputs and offered load fixed. Change only
//! whether the worker gets a second chance to sleep before its deadline.
use super::{
    Counters, Experiment, PERIOD, RATE, SEED, SHIFT, TICKS, WARMUP, Window, audit, now_ms,
    wait_until, write_new,
};
use crate::streams::{bench::paired::quartiles, read_bounded};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    path::Path,
    time::{Duration, Instant},
};

const SHORT: u64 = 15;
const LONG: u64 = 300;
const ROWS_PER_SECOND: u64 = 1000;
const EARLY_MS: u64 = 2;
const PAIRS: usize = 8;

// The first, fixed-duration recording predates the long option.
fn original_duration() -> u64 {
    SHORT
}

#[derive(Serialize, Deserialize)]
struct Trial {
    start_ms: i64,
    early_ms: u64,
    sleeps: u64,
    window: Window,
}

#[derive(Serialize, Deserialize)]
struct Pair {
    control: bool,
    baseline_first: bool,
    baseline: Trial,
    candidate: Trial,
}

#[derive(Serialize, Deserialize)]
struct Study {
    system: String,
    seed: u64,
    learning_rate: f64,
    flip_every: usize,
    warmup: usize,
    rows_per_second: u64,
    period_ms: u64,
    #[serde(default = "original_duration")]
    trial_seconds: u64,
    pairs: Vec<Pair>,
}

// Each round has one A/A control and one A/B comparison. Balance both
// which pair runs first and which member of a pair runs first.
fn design() -> impl Iterator<Item = (bool, bool)> {
    (0..PAIRS).flat_map(|round| {
        let first = round % 2 == 0;
        let control_first = round % 4 < 2;
        [(control_first, first), (!control_first, first)]
    })
}

fn trial(early_ms: u64, seconds: u64) -> Result<Trial> {
    let mut model = Experiment::default();
    let mut warm = Counters::default();
    for _ in 0..WARMUP {
        model.process(&mut warm, None)?;
    }
    let mut sleeps = 0;
    let advance = Duration::from_millis(early_ms);
    let start_ms = now_ms()?;
    let start = Instant::now();
    let stats = model.window(ROWS_PER_SECOND, start, 0, seconds, |due| {
        if early_ms > 0
            && let Some(early) = due.checked_sub(advance)
        {
            sleeps += u64::from(wait_until(early));
        }
        // Overslept? No second sleep, no spin and no change to the drop rule.
        sleeps += u64::from(wait_until(due));
    })?;
    let window = stats.summary(seconds, start.elapsed());
    Ok(Trial {
        start_ms,
        early_ms,
        sleeps,
        window,
    })
}

impl Study {
    fn check(&self) -> Result<()> {
        let seconds = self.trial_seconds;
        ensure!(
            self.pairs.len() == 2 * PAIRS
                && matches!(seconds, SHORT | LONG)
                && !self.system.is_empty()
                && self.seed == SEED
                && self.learning_rate == RATE
                && self.flip_every == SHIFT
                && self.warmup == WARMUP
                && self.rows_per_second == ROWS_PER_SECOND
                && self.period_ms == PERIOD.as_millis() as u64,
            "different scheduler experiment"
        );
        let mut last = 0;
        for (pair, (control, first)) in self.pairs.iter().zip(design()) {
            ensure!(
                pair.control == control
                    && pair.baseline_first == first
                    && pair.baseline.early_ms == 0
                    && pair.candidate.early_ms == if control { 0 } else { EARLY_MS },
                "unexpected wait policy or pair order"
            );
            let mut trials = [&pair.baseline, &pair.candidate];
            if !first {
                trials.reverse();
            }
            for trial in trials {
                let w = &trial.window;
                // Wall time establishes trial order only. Clock corrections
                // can shorten start-to-start gaps; time trials with Instant.
                ensure!(
                    trial.start_ms > last
                        && w.until_s == seconds
                        && w.completed > 0
                        && w.elapsed_ns >= seconds * 1_000_000_000
                        && trial.sleeps <= seconds * TICKS * (1 + u64::from(trial.early_ms > 0)),
                    "invalid scheduler trial"
                );
                last = trial.start_ms;
                w.check(ROWS_PER_SECOND, seconds)?;
                audit::check_errors(std::slice::from_ref(w), w)?;
            }
        }
        Ok(())
    }

    fn print(&self) -> Result<()> {
        self.check()?;
        let seconds = self.trial_seconds;
        println!("{PAIRS} pairs each · {seconds} seconds/trial · {ROWS_PER_SECOND} offered rows/s");
        for control in [true, false] {
            let pairs: Vec<_> = self.pairs.iter().filter(|p| p.control == control).collect();
            let response = |t: &Trial| t.window.response_ns.as_ref().unwrap().p99 as f64 / 1e6;
            let changes: Vec<_> = pairs
                .iter()
                .map(|p| response(&p.candidate) - response(&p.baseline))
                .collect();
            let wins = changes.iter().filter(|&&v| v < 0.).count();
            let [q1, median, q3] = quartiles(changes);
            let label = if control {
                "Control A/A"
            } else {
                "Single/split"
            };
            println!(
                "{label} · Δ response p99 {median:+.3} ms [{q1:+.3}, {q3:+.3}] · lower in {wins}/{PAIRS} pairs"
            );
            for candidate in [false, true] {
                let trials: Vec<_> = pairs
                    .iter()
                    .map(|p| if candidate { &p.candidate } else { &p.baseline })
                    .collect();
                let median =
                    |f: fn(&Trial) -> f64| quartiles(trials.iter().map(|t| f(t)).collect())[1];
                let sum = |f: fn(&Trial) -> u64| trials.iter().map(|t| f(t)).sum::<u64>();
                let late = sum(|t| t.window.late);
                let dropped = sum(|t| t.window.dropped);
                let offered = PAIRS as u64 * seconds * ROWS_PER_SECOND;
                let on_time = 100. * (offered - late - dropped) as f64 / offered as f64;
                println!(
                    "  {} · median p99: predict {:.0} ns, update {:.0} ns, response {:.3} ms · {on_time:.3}% on time · {late} late · {dropped} dropped · {} sleeps",
                    if candidate { "B" } else { "A" },
                    median(|t| t.window.predict_ns.as_ref().unwrap().p99 as f64),
                    median(|t| t.window.update_ns.as_ref().unwrap().p99 as f64),
                    median(response),
                    sum(|t| t.sleeps)
                );
            }
        }
        Ok(())
    }
}

fn load(path: &Path) -> Result<Study> {
    Ok(serde_json::from_slice(&read_bounded(path, 128 * 1024)?)?)
}

pub(in crate::streams) fn review(path: &Path) -> Result<()> {
    load(path)?.print()
}

pub(in crate::streams) fn archive(root: &Path) -> Result<()> {
    let short = load(&root.join("waits.json"))?;
    let long = load(&root.join("waits-long.json"))?;
    ensure!(
        short.trial_seconds == SHORT && long.trial_seconds == LONG && short.system == long.system,
        "expected 15-second and five-minute wait trials on the same host"
    );
    short.check()?;
    long.check()
}

pub(in crate::streams) fn run(output: &Path, long: bool) -> Result<()> {
    ensure!(!output.try_exists()?, "choose a new output file");
    if let Some(parent) = output.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let seconds = if long { LONG } else { SHORT };
    let system = crate::report::system()?;
    let mut pairs = Vec::new();
    for (control, baseline_first) in design() {
        let early = if control { 0 } else { EARLY_MS };
        let (baseline, candidate) = if baseline_first {
            (trial(0, seconds)?, trial(early, seconds)?)
        } else {
            let candidate = trial(early, seconds)?;
            (trial(0, seconds)?, candidate)
        };
        pairs.push(Pair {
            control,
            baseline_first,
            baseline,
            candidate,
        });
    }
    let study = Study {
        system,
        seed: SEED,
        learning_rate: RATE,
        flip_every: SHIFT,
        warmup: WARMUP,
        rows_per_second: ROWS_PER_SECOND,
        period_ms: PERIOD.as_millis() as u64,
        trial_seconds: seconds,
        pairs,
    };
    // Retain the original measurements even if offline verification fails.
    write_new(output, &study)?;
    study.print()
}

#[test]
fn reject_a_mislabeled_control_or_a_reordered_trial() -> Result<()> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../docs/streams/waits.json");
    let mut study = load(&path)?;
    study.check()?;
    study.trial_seconds = LONG;
    assert!(study.check().is_err());
    study.trial_seconds = SHORT;
    let first = &mut study.pairs[0];
    first.candidate.early_ms = EARLY_MS;
    assert!(study.check().is_err());
    let first = &mut study.pairs[0];
    first.candidate.early_ms = 0;
    std::mem::swap(&mut first.baseline, &mut first.candidate);
    assert!(study.check().is_err());
    Ok(())
}
