use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use sklearn_bench::online::{Learner, RATE, SEED, SHIFT, Signal, WARMUP};

const BLOCK: usize = 64;
const THRESHOLD: f64 = 0.04;

pub(super) mod replicates;

#[derive(Serialize, Deserialize, PartialEq)]
pub(super) struct Report {
    seed: u64,
    rate: f64,
    warmup: usize,
    shift_after: usize,
    window: usize,
    threshold: f64,
    pub recovered_after: Option<usize>,
    windows: Vec<Window>,
}

#[derive(Serialize, Deserialize, PartialEq)]
struct Window {
    first_row: usize,
    online_rmse: f64,
    frozen_rmse: f64,
    persistence_rmse: f64,
}

impl Report {
    pub fn same_scenario(&self, other: &Self) -> bool {
        self.seed == other.seed
            && self.warmup == other.warmup
            && self.shift_after == other.shift_after
            && self.window == other.window
            && self.threshold == other.threshold
            && self
                .windows
                .iter()
                .map(|w| w.first_row)
                .eq(other.windows.iter().map(|w| w.first_row))
    }
}

pub(super) fn run() -> Result<Report> {
    with_rate(RATE)
}

pub(super) fn with_rate(rate: f64) -> Result<Report> {
    scenario(rate, SEED)
}

fn scenario(rate: f64, seed: u64) -> Result<Report> {
    let mut stream = Signal::with_seed(seed);
    let mut learner = Learner::with_rate(rate);
    let mut previous = 0.;
    let mut windows = vec![];
    let mut recovered_after = None;
    let mut below = 0;
    for offset in (0..2 * SHIFT).step_by(BLOCK) {
        let mut sse = [0.; 3];
        for _ in 0..BLOCK {
            let (x, y) = stream.sample();
            if offset >= WARMUP {
                let online = learner.predict(&x)?;
                let frozen = learner.frozen(&x)?.context("missing snapshot")?;
                for (sum, p) in sse.iter_mut().zip([online, frozen, previous]) {
                    *sum += (p - y[0]).powi(2);
                }
            }
            learner.learn(&x, &y, WARMUP)?;
            previous = y[0];
        }
        if offset >= WARMUP {
            let [online_rmse, frozen_rmse, persistence_rmse] =
                sse.map(|s| (s / BLOCK as f64).sqrt());
            windows.push(Window {
                first_row: offset + 1,
                online_rmse,
                frozen_rmse,
                persistence_rmse,
            });
            if offset >= SHIFT {
                below = if online_rmse <= THRESHOLD {
                    below + 1
                } else {
                    0
                };
                if below == 2 {
                    recovered_after.get_or_insert(offset + BLOCK - SHIFT);
                }
            }
        }
    }
    Ok(Report {
        seed,
        rate,
        warmup: WARMUP,
        shift_after: SHIFT,
        window: BLOCK,
        threshold: THRESHOLD,
        recovered_after,
        windows,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_adaptive_predictor_recovers_after_the_sign_flip() -> Result<()> {
        let report = run()?;
        let flip = (SHIFT - WARMUP) / BLOCK;
        let before = &report.windows[flip - 1];
        let shock = &report.windows[flip];
        let end = report.windows.last().unwrap();
        assert!(before.online_rmse < THRESHOLD && before.frozen_rmse < THRESHOLD);
        assert!(shock.online_rmse > 0.5 && shock.frozen_rmse > 1.);
        assert!(
            report
                .recovered_after
                .is_some_and(|n| (2 * BLOCK..SHIFT).contains(&n))
        );
        assert!(end.online_rmse < THRESHOLD && end.frozen_rmse > 1.);
        Ok(())
    }
}
