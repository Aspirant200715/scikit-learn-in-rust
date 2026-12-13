use super::{UNLABELED, known_classes};
use crate::{Axis, Error, Labels, Matrix, Result, argmax, check};

#[derive(Debug, Clone, Copy)]
pub enum Criterion {
    /// Assign a pseudo-label only above this posterior probability.
    Threshold(f64),
    /// Select at most k examples each round; earlier rows win ties.
    KBest(usize),
}

#[derive(Debug, Clone, Copy)]
pub struct SelfTrainingClassifier {
    pub criterion: Criterion,
    pub max_iter: Option<usize>,
}

impl Default for SelfTrainingClassifier {
    fn default() -> Self {
        Self {
            criterion: Criterion::Threshold(0.75),
            max_iter: Some(10),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Termination {
    AllLabeled,
    NoChange,
    MaxIter,
}

pub struct SelfTrained<M> {
    pub estimator: M,
    pub transduction: Labels,
    /// Zero for original labels; None if still unassigned at termination.
    pub labeled_iter: Vec<Option<usize>>,
    pub n_iter: usize,
    pub termination: Termination,
}

impl SelfTrainingClassifier {
    /// Refit on all available labels after every round. `probabilities`
    /// must return one column per known class in increasing class-ID order.
    ///
    /// ```
    /// use sklearn_rust::{array, naive_bayes::GaussianNB, semi_supervised::*};
    /// let x = array![[0.], [0.1], [0.2], [4.], [4.1]];
    /// let y = array![2, 2, UNLABELED, 8, 8];
    /// let fit = SelfTrainingClassifier::default()
    ///     .fit(&x, &y, GaussianNB::fit, GaussianNB::predict_proba)?;
    /// assert_eq!(fit.transduction[2], 2);
    /// # Ok::<_, sklearn_rust::Error>(())
    /// ```
    pub fn fit<M>(
        &self,
        x: &Matrix,
        y: &Labels,
        train: impl Fn(&Matrix, &Labels) -> Result<M>,
        probabilities: impl Fn(&M, &Matrix) -> Result<Matrix>,
    ) -> Result<SelfTrained<M>> {
        check(x, x.ncols())?;
        if x.nrows() != y.len() {
            return Err("expected one label per training row");
        }
        self.fit_indexed(
            y,
            |ids, targets| train(&x.select(Axis(0), ids), &targets),
            |model, ids| probabilities(model, &x.select(Axis(0), ids)),
            std::convert::identity,
        )
    }

    /// Supply row access through callbacks for sparse or externally stored data.
    /// The training callback receives row IDs and their current labels. Prediction
    /// must return rows in the requested order and columns in sorted class order.
    /// `invalid` converts validation failures to the callbacks' error type.
    pub fn fit_indexed<M, E>(
        &self,
        y: &Labels,
        train: impl Fn(&[usize], Labels) -> std::result::Result<M, E>,
        probabilities: impl Fn(&M, &[usize]) -> std::result::Result<Matrix, E>,
        invalid: fn(Error) -> E,
    ) -> std::result::Result<SelfTrained<M>, E> {
        if matches!(self.criterion, Criterion::KBest(0))
            || matches!(self.criterion, Criterion::Threshold(t) if !(0.0..1.0).contains(&t))
        {
            return Err(invalid("expected threshold in [0,1) or positive k"));
        }
        let classes = known_classes(y).map_err(invalid)?;
        let mut labels = y.clone();
        let mut labeled_iter: Vec<_> = y.iter().map(|&v| (v != UNLABELED).then_some(0)).collect();
        let mut n_iter = 0;
        let (estimator, termination) = loop {
            let (known, unknown): (Vec<_>, Vec<_>) =
                (0..labels.len()).partition(|&i| labels[i] != UNLABELED);
            let estimator = train(&known, labels.select(Axis(0), &known))?;
            if unknown.is_empty() || self.max_iter == Some(n_iter) {
                let reason = if unknown.is_empty() {
                    Termination::AllLabeled
                } else {
                    Termination::MaxIter
                };
                break (estimator, reason);
            }
            let p = probabilities(&estimator, &unknown)?;
            if p.dim() != (unknown.len(), classes.len())
                || p.iter().any(|v| !(0.0..=1.0).contains(v))
            {
                return Err(invalid("invalid probability matrix"));
            }
            n_iter += 1;
            let mut choices: Vec<_> = unknown
                .into_iter()
                .zip(p.rows())
                .map(|(i, row)| {
                    let j = argmax(row);
                    (i, classes[j], row[j])
                })
                .collect();
            match self.criterion {
                Criterion::Threshold(t) => choices.retain(|v| v.2 > t),
                Criterion::KBest(k) if k < choices.len() => {
                    choices
                        .select_nth_unstable_by(k, |a, b| b.2.total_cmp(&a.2).then(a.0.cmp(&b.0)));
                    choices.truncate(k);
                }
                _ => (),
            }
            if choices.is_empty() {
                let reason = if self.max_iter == Some(n_iter) {
                    Termination::MaxIter
                } else {
                    Termination::NoChange
                };
                break (estimator, reason);
            }
            for (i, c, _) in choices {
                labels[i] = c;
                labeled_iter[i] = Some(n_iter);
            }
        };
        Ok(SelfTrained {
            estimator,
            transduction: labels,
            labeled_iter,
            n_iter,
            termination,
        })
    }
}
