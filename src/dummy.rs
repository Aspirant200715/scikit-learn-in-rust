//! Training-only baselines. Predictions ignore feature values.
use crate::{
    Labels, Matrix, Result, Vector, argmax, check, classes, preprocessing::quantile, supervised,
};
#[cfg(feature = "full")]
pub use ferrolearn_model_sel::dummy::{
    self as backend, DummyClassifierStrategy, DummyRegressorStrategy,
};

/// Predict the most common label, with probabilities equal to class frequencies.
pub struct DummyClassifier {
    width: usize,
    classes: Vec<usize>,
    priors: Vector,
}

impl DummyClassifier {
    pub fn fit(x: &Matrix, y: &Labels) -> Result<Self> {
        let classes = classes(x, y)?;
        let mut priors = Vector::zeros(classes.len());
        for label in y {
            priors[classes.binary_search(label).unwrap()] += 1.;
        }
        priors /= y.len() as f64;
        Ok(Self {
            width: x.ncols(),
            classes,
            priors,
        })
    }
    pub fn classes(&self) -> &[usize] {
        &self.classes
    }
    pub fn priors(&self) -> &Vector {
        &self.priors
    }
    pub fn predict(&self, x: &Matrix) -> Result<Labels> {
        check(x, self.width)?;
        Ok(Labels::from_elem(
            x.nrows(),
            self.classes[argmax(self.priors.view())],
        ))
    }
    pub fn predict_proba(&self, x: &Matrix) -> Result<Matrix> {
        check(x, self.width)?;
        Ok(self
            .priors
            .broadcast((x.nrows(), self.classes.len()))
            .unwrap()
            .to_owned())
    }
}

#[derive(Clone, Copy)]
pub enum Statistic {
    Mean,
    Median,
}

/// Predict the training mean (squared loss) or median (absolute loss).
pub struct DummyRegressor {
    width: usize,
    constant: f64,
}

impl DummyRegressor {
    pub fn fit(x: &Matrix, y: &Vector, stat: Statistic) -> Result<Self> {
        supervised(x, y)?;
        let constant = match stat {
            Statistic::Mean => y.mean().unwrap(),
            Statistic::Median => {
                let mut sorted = y.to_vec();
                sorted.sort_unstable_by(f64::total_cmp);
                quantile(&sorted, 0.5)
            }
        };
        if !constant.is_finite() {
            return Err("baseline overflow; rescale targets");
        }
        Ok(Self {
            width: x.ncols(),
            constant,
        })
    }
    pub fn constant(&self) -> f64 {
        self.constant
    }
    pub fn predict(&self, x: &Matrix) -> Result<Vector> {
        check(x, self.width)?;
        Ok(Vector::from_elem(x.nrows(), self.constant))
    }
}
