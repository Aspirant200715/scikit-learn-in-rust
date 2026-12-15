//! Validate classifier snapshots before exposing any of the one-vs-rest fits.
use super::{
    SGDClassifier, SgdClassWeight, SgdClassifierFit, SgdLoss, SgdOptions, SgdRate, SolverStop,
    State, valid_class_weights,
};
use serde::{Deserialize, Deserializer, de::Error};

pub(super) fn weights<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<f64>, D::Error> {
    let weights = Vec::deserialize(d)?;
    if !valid_class_weights(&weights) {
        return Err(D::Error::custom("invalid SGD class weights"));
    }
    Ok(weights)
}

impl<'de> Deserialize<'de> for SGDClassifier {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename = "SGDClassifier", deny_unknown_fields)]
        struct Config {
            loss: SgdLoss,
            class_weight: SgdClassWeight,
            options: SgdOptions,
        }
        let Config {
            loss,
            class_weight,
            options,
        } = Config::deserialize(d)?;
        options.validate(loss, true).map_err(D::Error::custom)?;
        Ok(Self {
            loss,
            class_weight,
            options,
        })
    }
}

impl<'de> Deserialize<'de> for SgdClassifierFit {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename = "SgdClassifierFit", deny_unknown_fields)]
        struct Snapshot {
            config: SGDClassifier,
            classes: Vec<usize>,
            states: Vec<State>,
        }
        let Snapshot {
            config,
            classes,
            states,
        } = Snapshot::deserialize(d)?;
        let k = classes.len();
        if k < 2
            || classes.windows(2).any(|pair| pair[0] >= pair[1])
            || states.len() != if k == 2 { 1 } else { k }
            || matches!(&config.class_weight, SgdClassWeight::Values(v) if v.len() != k)
        {
            return Err(D::Error::custom("invalid SGD class layout"));
        }
        let width = states[0].model().coef.len();
        let partial = states[0].stop_reason == SolverStop::PartialFit;
        if (partial && matches!(config.class_weight, SgdClassWeight::Balanced))
            || states.iter().any(|s| {
                (s.stop_reason == SolverStop::PartialFit) != partial
                    || !s.valid_snapshot(config.options, width)
            })
            || !compatible_clocks(&states, k, config.options, partial)
        {
            return Err(D::Error::custom("invalid fitted SGD classifier state"));
        }
        Ok(Self {
            config,
            classes,
            states,
        })
    }
}

// The first epoch establishes the best objective. Adaptive learning rates
// spend a full patience interval on each reduction before they can stop.
fn earliest_stop(cfg: SgdOptions) -> usize {
    let mut epochs = 1usize.saturating_add(cfg.n_iter_no_change);
    if let SgdRate::Adaptive(mut rate) = cfg.learning_rate {
        while rate > 1e-6 {
            epochs = epochs.saturating_add(cfg.n_iter_no_change);
            rate /= 5.;
        }
    }
    epochs
}

fn compatible_clocks(states: &[State], k: usize, cfg: SgdOptions, partial: bool) -> bool {
    if partial {
        let first = &states[0];
        if states.iter().all(|s| s.seen == first.seen) {
            return states.iter().all(|s| s.averaged == first.averaged);
        }
        return continued_fit(states, k, cfg);
    }

    // Early stopping is independent per class, but each epoch visits the
    // same training rows. A full fit discovers all its classes in those rows.
    let rows = states[0].seen / states[0].iterations;
    let earliest = earliest_stop(cfg);
    if rows < k
        || cfg.max_iter.checked_mul(rows).is_none()
        || states.iter().any(|s| {
            s.seen / s.iterations != rows
                || (s.stop_reason == SolverStop::Converged && s.iterations < earliest)
        })
    {
        return false;
    }
    // PA-I skips zero-norm rows in every class, regardless of shuffle order.
    // Recover the common number of non-skipped rows per epoch if observable.
    if let (SgdRate::Pa1(_), Some(start), Some(s)) = (
        cfg.learning_rate,
        cfg.average,
        states.iter().find(|s| s.averaged > 0),
    ) {
        let before = start - 1;
        let updates = s.averaged + before;
        let active = updates / s.iterations;
        return states
            .iter()
            .all(|s| s.averaged == (active * s.iterations).saturating_sub(before));
    }
    true
}

// A partial_fit following an early-stopped fit resets iterations to one
// but adds the same positive number of rows to every previous sample clock.
// Thus seen[j] = rows * epochs[j] + online, with a common original row count.
fn continued_fit(states: &[State], k: usize, cfg: SgdOptions) -> bool {
    let earliest = earliest_stop(cfg);
    if cfg.tol.is_none() || earliest >= cfg.max_iter {
        return false;
    }
    let mut clocks: Vec<_> = states.iter().map(|s| (s.seen, s.averaged)).collect();
    clocks.sort_unstable();
    let mut gap = 0;
    for pair in clocks.windows(2) {
        let (a, u) = pair[0];
        let (b, v) = pair[1];
        // Skips can reduce an average-count gap, never reverse or widen it.
        if v < u || v - u > b - a {
            return false;
        }
        let mut d = b - a;
        while d != 0 {
            (gap, d) = (d, gap % d);
        }
    }
    let first = clocks[0].0;
    let span = clocks.last().unwrap().0 - first;
    let min_rows = k.max(span.div_ceil(cfg.max_iter - earliest));
    let max_rows = ((first - 1) / earliest).min(usize::MAX / cfg.max_iter);
    if min_rows > max_rows || gap < min_rows {
        return false;
    }
    // The original row count must divide every clock gap. Check the shorter
    // interval of candidate divisors (row counts or their paired epoch gaps).
    let min_epochs = gap.div_ceil(max_rows);
    let max_epochs = gap / min_rows;
    if max_rows - min_rows < max_epochs.saturating_sub(min_epochs) {
        (min_rows..=max_rows).any(|rows| gap.is_multiple_of(rows))
    } else {
        (min_epochs..=max_epochs).any(|epochs| gap.is_multiple_of(epochs))
    }
}
