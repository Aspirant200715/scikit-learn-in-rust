//! Streaming single-label scores without storing rows or a square confusion matrix.
use crate::{Labels, Result};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Default, Debug)]
struct Counts {
    actual: usize,
    predicted: usize,
    correct: usize,
}

/// Mergeable classification counts, using space proportional to the number
/// of distinct labels. A default state is empty. Compute scores *after*
/// combining batches: averaging batch F1s gives a different result.
#[derive(Clone, Default, Debug)]
pub struct ClassificationStats {
    rows: usize,
    classes: BTreeMap<usize, Counts>,
}

impl ClassificationStats {
    pub fn from_batch(actual: &Labels, predicted: &Labels) -> Result<Self> {
        let mut state = Self::default();
        state.partial_fit(actual, predicted)?;
        Ok(state)
    }

    pub fn partial_fit(&mut self, actual: &Labels, predicted: &Labels) -> Result<()> {
        if actual.is_empty() || actual.len() != predicted.len() {
            return Err("expected two nonempty vectors of equal length");
        }
        self.rows = self
            .rows
            .checked_add(actual.len())
            .ok_or("sample count overflow")?;
        for (&a, &p) in actual.iter().zip(predicted) {
            let counts = self.classes.entry(a).or_default();
            counts.actual += 1;
            counts.correct += usize::from(a == p);
            self.classes.entry(p).or_default().predicted += 1;
        }
        Ok(())
    }

    pub fn merge(&mut self, other: &Self) -> Result<()> {
        // Every individual count is bounded by the total row count.
        self.rows = self
            .rows
            .checked_add(other.rows)
            .ok_or("sample count overflow")?;
        for (&class, b) in &other.classes {
            let a = self.classes.entry(class).or_default();
            a.actual += b.actual;
            a.predicted += b.predicted;
            a.correct += b.correct;
        }
        Ok(())
    }

    pub fn count(&self) -> usize {
        self.rows
    }

    /// Number of true observations for a label, including zero for absent labels.
    pub fn support(&self, class: usize) -> usize {
        self.classes.get(&class).map_or(0, |c| c.actual)
    }

    pub fn accuracy(&self) -> Result<f64> {
        if self.rows == 0 {
            return Err("cannot score an empty stream");
        }
        let hits = self.classes.values().map(|c| c.correct).sum::<usize>();
        Ok(hits as f64 / self.rows as f64)
    }

    /// Macro recall over labels present in the true observations.
    pub fn balanced_accuracy(&self) -> Result<f64> {
        if self.rows == 0 {
            return Err("cannot score an empty stream");
        }
        let present = self.classes.values().filter(|c| c.actual != 0);
        let n = present.clone().count();
        Ok(present
            .map(|c| c.correct as f64 / c.actual as f64)
            .sum::<f64>()
            / n as f64)
    }

    /// One-vs-rest F1. A label absent on both sides scores zero.
    pub fn f1(&self, class: usize) -> Result<f64> {
        if self.rows == 0 {
            return Err("cannot score an empty stream");
        }
        Ok(self.classes.get(&class).map_or(0., |c| {
            2. * c.correct as f64 / (c.actual as f64 + c.predicted as f64)
        }))
    }
}
