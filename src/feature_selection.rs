//! Apply a univariate scoring function and select features by rank or p-value.
use crate::{Axis, Matrix, Result, Vector, check};
#[cfg(feature = "full")]
pub use ferrolearn_preprocess::{
    RFE, RFECV, ScoreFunc, SelectFdr, SelectFpr, SelectFromModel, SelectFwe, SelectKBest,
    SelectPercentile, SequentialFeatureSelector, feature_selection as backend,
};

/// Keep features whose population variance is strictly above the threshold.
pub struct VarianceThreshold(pub f64);

pub struct VarianceMask {
    variances: Vector,
    selected: Selected,
}

impl VarianceThreshold {
    pub fn fit(&self, x: &Matrix) -> Result<VarianceMask> {
        if !self.0.is_finite() || self.0 < 0. {
            return Err("threshold must be finite and nonnegative");
        }
        let mut variances = crate::preprocessing::StandardScaler::fit(x)?.variance();
        let mut indices = Vec::new();
        for (j, v) in variances.iter_mut().enumerate() {
            // A constant such as 0.1 can differ from its accumulated mean.
            if x.column(j).iter().all(|&value| value == x[[0, j]]) {
                *v = 0.;
            }
            if !v.is_finite() {
                return Err("variance overflow");
            }
            if *v > self.0 {
                indices.push(j);
            }
        }
        if indices.is_empty() {
            return Err("no features exceed the variance threshold");
        }
        Ok(VarianceMask {
            variances,
            selected: Selected {
                indices,
                width: x.ncols(),
            },
        })
    }
}

impl VarianceMask {
    pub fn variances(&self) -> &Vector {
        &self.variances
    }
    pub fn indices(&self) -> &[usize] {
        &self.selected.indices
    }
    pub fn transform(&self, x: &Matrix) -> Result<Matrix> {
        self.selected.transform(x)
    }
}

pub enum GenericUnivariateSelect {
    KBest(usize),
    Percentile(f64),
    Fpr(f64),
    Fdr(f64),
    Fwe(f64),
}
pub struct Selected {
    pub indices: Vec<usize>,
    width: usize,
}
impl Selected {
    pub fn transform(&self, x: &Matrix) -> Result<Matrix> {
        check(x, self.width)?;
        Ok(x.select(Axis(1), &self.indices))
    }
}
impl GenericUnivariateSelect {
    /// The callback returns one (score, p-value) per feature, using training data only.
    pub fn fit<Y>(
        &self,
        x: &Matrix,
        y: &Y,
        score: impl FnOnce(&Matrix, &Y) -> Result<(Vector, Vector)>,
    ) -> Result<Selected> {
        check(x, x.ncols())?;
        let (scores, p) = score(x, y)?;
        let width = x.ncols();
        if scores.len() != width
            || p.len() != width
            || p.iter().any(|v| !(0.0..=1.0).contains(v))
            || scores.iter().any(|v| v.is_nan())
        {
            return Err("invalid univariate scores");
        }
        let mut indices: Vec<_> = (0..width).collect();
        indices.sort_by(|&i, &j| scores[j].total_cmp(&scores[i]));
        match *self {
            Self::KBest(k) if k <= width => indices.truncate(k),
            Self::Percentile(q) if (0.0..=100.).contains(&q) => {
                indices.truncate((width as f64 * q / 100.) as usize)
            }
            Self::Fpr(a) | Self::Fdr(a) | Self::Fwe(a) if (0.0..=1.).contains(&a) => {
                indices.sort_by(|&i, &j| p[i].total_cmp(&p[j]));
                match self {
                    Self::Fpr(_) => indices.retain(|&i| p[i] < a),
                    Self::Fwe(_) => indices.retain(|&i| p[i] < a / width as f64),
                    _ => {
                        let keep = (1..=width)
                            .rev()
                            .find(|&k| p[indices[k - 1]] <= a * k as f64 / width as f64);
                        indices.truncate(keep.unwrap_or(0));
                    }
                }
            }
            _ => return Err("invalid selection threshold"),
        }
        indices.sort_unstable();
        Ok(Selected { indices, width })
    }
}
