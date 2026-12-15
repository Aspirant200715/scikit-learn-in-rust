use crate::Result;
use std::collections::VecDeque;

/// Exact one-based order statistic of the last `window` absolute errors.
/// Ties occupy separate ranks. The first result is available when the window
/// fills; no interpolation is performed.
///
/// Storage is O(window) and allocated up front. Each update takes O(window)
/// time in the worst case; querying the selected error takes O(1).
///
/// With `serde`, checkpoints store the parameters, total count and retained
/// errors from oldest to newest. Use a format that round-trips `f64` for
/// exact continuation. Loading rebuilds the sorted index.
#[derive(Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct RollingErrorRank {
    window: usize,
    rank: usize,
    count: usize,
    errors: VecDeque<f64>,
    #[cfg_attr(feature = "serde", serde(skip))]
    sorted: Vec<f64>,
}

impl Clone for RollingErrorRank {
    fn clone(&self) -> Self {
        // Keep the spare capacity even when cloning a partially filled window.
        let mut errors = VecDeque::with_capacity(self.window);
        errors.extend(&self.errors);
        let mut sorted = Vec::with_capacity(self.window);
        sorted.extend_from_slice(&self.sorted);
        Self {
            errors,
            sorted,
            ..*self
        }
    }
}

fn validate_error(error: f64) -> Result<()> {
    if !error.is_finite() || error < 0. {
        return Err("expected a finite nonnegative absolute error");
    }
    Ok(())
}

impl RollingErrorRank {
    pub const MAX_WINDOW: usize = 65_536;

    /// Start an empty window of size `1..=MAX_WINDOW`. Rank 1 selects its
    /// minimum and rank `window` its maximum.
    pub fn new(window: usize, rank: usize) -> Result<Self> {
        if !(1..=Self::MAX_WINDOW).contains(&window) {
            return Err("expected a window of 1 to 65536 errors");
        }
        if !(1..=window).contains(&rank) {
            return Err("expected a one-based rank within the window");
        }
        Ok(Self {
            window,
            rank,
            count: 0,
            errors: VecDeque::with_capacity(window),
            sorted: Vec::with_capacity(window),
        })
    }

    /// Record one finite, nonnegative error, evicting the oldest if full.
    /// Invalid errors and count overflow leave the window intact.
    pub fn partial_fit_one(&mut self, error: f64) -> Result<()> {
        validate_error(error)?;
        let count = self.count.checked_add(1).ok_or("sample count overflow")?;
        let position = |v| self.sorted.partition_point(|x| x.total_cmp(&v).is_lt());
        let insert = position(error);
        if self.errors.len() == self.window {
            // Both positions refer to the old index. Shift only the interval
            // between them, removing exactly one copy even when values tie.
            let remove = position(self.errors.pop_front().unwrap());
            if remove < insert {
                self.sorted.copy_within(remove + 1..insert, remove);
                self.sorted[insert - 1] = error;
            } else {
                self.sorted.copy_within(insert..remove, insert + 1);
                self.sorted[insert] = error;
            }
        } else {
            self.sorted.insert(insert, error);
        }
        self.errors.push_back(error);
        self.count = count;
        Ok(())
    }

    /// The selected error, or `None` until the window is full.
    pub fn value(&self) -> Option<f64> {
        (self.errors.len() == self.window).then(|| self.sorted[self.rank - 1])
    }

    pub fn window(&self) -> usize {
        self.window
    }

    pub fn rank(&self) -> usize {
        self.rank
    }

    /// Total accepted errors, including those already evicted.
    pub fn count(&self) -> usize {
        self.count
    }

    /// Retained errors in chronological order, oldest first.
    pub fn errors(&self) -> impl ExactSizeIterator<Item = f64> + DoubleEndedIterator {
        self.errors.iter().copied()
    }
}

#[cfg(feature = "serde")]
mod checkpoint {
    use super::{RollingErrorRank, validate_error};
    use serde::{
        Deserialize, Deserializer,
        de::{Error, SeqAccess, Visitor},
    };
    use std::fmt;

    // Bound decoding even when errors precede the parameters or the format
    // provides no sequence length.
    fn read_errors<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<f64>, D::Error> {
        struct Errors;
        impl<'de> Visitor<'de> for Errors {
            type Value = Vec<f64>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "at most {} errors", RollingErrorRank::MAX_WINDOW)
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let size = seq.size_hint().unwrap_or(0);
                if size > RollingErrorRank::MAX_WINDOW {
                    return Err(A::Error::invalid_length(size, &self));
                }
                let mut errors = Vec::with_capacity(size);
                while let Some(error) = seq.next_element()? {
                    if errors.len() == RollingErrorRank::MAX_WINDOW {
                        return Err(A::Error::invalid_length(errors.len() + 1, &self));
                    }
                    validate_error(error).map_err(A::Error::custom)?;
                    errors.push(error);
                }
                Ok(errors)
            }
        }
        d.deserialize_seq(Errors)
    }

    impl<'de> Deserialize<'de> for RollingErrorRank {
        fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
            #[derive(Deserialize)]
            #[serde(rename = "RollingErrorRank", deny_unknown_fields)]
            struct Snapshot {
                window: usize,
                rank: usize,
                count: usize,
                #[serde(deserialize_with = "read_errors")]
                errors: Vec<f64>,
            }
            let Snapshot {
                window,
                rank,
                count,
                errors,
            } = Snapshot::deserialize(d)?;
            if errors.len() != count.min(window) {
                return Err(D::Error::custom("inconsistent retained error count"));
            }
            let mut state = Self::new(window, rank).map_err(D::Error::custom)?;
            state.count = count;
            state.errors.extend(&errors);
            state.sorted.extend_from_slice(&errors);
            state.sorted.sort_unstable_by(f64::total_cmp);
            Ok(state)
        }
    }
}
