//! Unweighted binary probability scores and uniform-width reliability diagrams.
use crate::{Labels, Result, Vector};

// Neumaier summation retains small contributions to long-running totals.
// Carry the correction across shard boundaries as well as scalar updates.
#[derive(Clone, Copy, Debug, Default)]
struct Sum {
    value: f64,
    correction: f64,
}

impl Sum {
    fn add(&mut self, x: f64) {
        let next = self.value + x;
        self.correction += if self.value.abs() >= x.abs() {
            (self.value - next) + x
        } else {
            (x - next) + self.value
        };
        self.value = next;
    }

    fn merge(&mut self, other: Self) {
        self.add(other.value);
        self.add(other.correction);
    }

    fn mean(&self, count: usize) -> f64 {
        (self.value + self.correction) / count as f64
    }
}

fn squared_error(actual: usize, probability: f64) -> Result<f64> {
    if actual > 1 {
        return Err("expected binary labels 0 or 1");
    }
    if !(0.0..=1.0).contains(&probability) {
        return Err("expected finite probabilities in [0, 1]");
    }
    Ok((probability - actual as f64).powi(2))
}

fn batch_loss(actual: &Labels, probability: &Vector) -> Result<Sum> {
    if actual.is_empty() || actual.len() != probability.len() {
        return Err("expected two nonempty vectors of equal length");
    }
    let mut loss = Sum::default();
    for (&y, &p) in actual.iter().zip(probability) {
        loss.add(squared_error(y, p)?);
    }
    Ok(loss)
}

/// Mean `(p - y)²` for labels 0 or 1 and finite probabilities of class 1
/// in `[0, 1]`. Both vectors must have the same nonzero length. A single
/// observed class is valid. The unweighted binary loss ranges from 0 to 1.
pub fn brier_score_loss(actual: &Labels, probability: &Vector) -> Result<f64> {
    Ok(batch_loss(actual, probability)?.mean(actual.len()))
}

/// One uniform probability interval. Both averages are `None` exactly
/// when `count` is zero.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReliabilityBin {
    pub count: usize,
    /// Mean predicted probability of class 1.
    pub mean_prediction: Option<f64>,
    /// Fraction of observations with label 1.
    pub observed_fraction: Option<f64>,
}

#[derive(Clone, Copy, Debug, Default)]
struct Bin {
    count: usize,
    positives: usize,
    probability: Sum,
}

/// Mergeable binary Brier loss and reliability diagram. Stores O(bins)
/// counts and sums, independent of stream length. Each observation has
/// unit weight and uses the same input rules as [`brier_score_loss`].
///
/// The first bin includes zero. Subsequent bins are open on the left and
/// closed on the right, so ties at internal edges go to the lower bin and
/// one belongs to the last bin. Only uniform widths are supported.
/// Failed updates and incompatible merges leave the state intact.
#[derive(Clone, Debug)]
pub struct BinaryCalibration {
    rows: usize,
    loss: Sum,
    edges: Vec<f64>,
    bins: Vec<Bin>,
}

impl BinaryCalibration {
    /// Upper bound on the number of bins, checked before allocation.
    pub const MAX_BINS: usize = 65_536;

    /// Start an empty stream with 1 through [`Self::MAX_BINS`] bins.
    pub fn new(bins: usize) -> Result<Self> {
        if !(1..=Self::MAX_BINS).contains(&bins) {
            return Err("expected 1 to 65536 calibration bins");
        }
        // Match np.linspace(0, 1, bins + 1): multiply by the rounded
        // step rather than dividing each index. Only interior edges matter.
        let step = 1. / bins as f64;
        Ok(Self {
            rows: 0,
            loss: Sum::default(),
            edges: (1..bins).map(|i| i as f64 * step).collect(),
            bins: vec![Bin::default(); bins],
        })
    }

    /// Initialize from a nonempty batch.
    pub fn from_batch(actual: &Labels, probability: &Vector, bins: usize) -> Result<Self> {
        let mut state = Self::new(bins)?;
        state.partial_fit(actual, probability)?;
        Ok(state)
    }

    // Every bin count, positive count and sum is bounded by the row count.
    fn add_rows(&mut self, rows: usize) -> Result<()> {
        self.rows = self.rows.checked_add(rows).ok_or("sample count overflow")?;
        Ok(())
    }

    fn record_bin(&mut self, actual: usize, probability: f64) {
        let index = self.edges.partition_point(|&edge| edge < probability);
        let bin = &mut self.bins[index];
        bin.count += 1;
        bin.positives += actual;
        bin.probability.add(probability);
    }

    /// Accumulate one observed label and the forecast probability of class 1.
    pub fn partial_fit_one(&mut self, actual: usize, probability: f64) -> Result<()> {
        let loss = squared_error(actual, probability)?;
        self.add_rows(1)?;
        self.loss.add(loss);
        self.record_bin(actual, probability);
        Ok(())
    }

    /// Validate the entire batch before updating any counts or sums.
    pub fn partial_fit(&mut self, actual: &Labels, probability: &Vector) -> Result<()> {
        let loss = batch_loss(actual, probability)?;
        self.add_rows(actual.len())?;
        self.loss.merge(loss);
        for (&y, &p) in actual.iter().zip(probability) {
            self.record_bin(y, p);
        }
        Ok(())
    }

    /// Combine streams with identical bin counts, including empty streams.
    pub fn merge(&mut self, other: &Self) -> Result<()> {
        if self.bins.len() != other.bins.len() {
            return Err("incompatible calibration bin counts");
        }
        self.add_rows(other.rows)?;
        self.loss.merge(other.loss);
        for (a, b) in self.bins.iter_mut().zip(&other.bins) {
            a.count += b.count;
            a.positives += b.positives;
            a.probability.merge(b.probability);
        }
        Ok(())
    }

    pub fn count(&self) -> usize {
        self.rows
    }

    /// Mean squared error of the original forecasts, independent of the
    /// binning. An empty stream has no score and returns an error.
    pub fn brier_score_loss(&self) -> Result<f64> {
        if self.rows == 0 {
            return Err("cannot score an empty stream");
        }
        Ok(self.loss.mean(self.rows))
    }

    /// All bins in ascending probability order, including empty bins.
    pub fn bins(&self) -> impl ExactSizeIterator<Item = ReliabilityBin> {
        self.bins.iter().map(|bin| ReliabilityBin {
            count: bin.count,
            mean_prediction: (bin.count > 0).then(|| bin.probability.mean(bin.count)),
            observed_fraction: (bin.count > 0).then(|| bin.positives as f64 / bin.count as f64),
        })
    }
}
