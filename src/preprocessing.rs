//! Feature transformations, categorical encodings and incremental scaling.
use crate::{Axis, Matrix, Result, Vector, check};
use rayon::prelude::*;

mod scaling;
pub use scaling::{MaxAbsScaler, MinMaxScaler, RobustScaler};
mod quantiles;
pub use quantiles::{QuantileMap, QuantileOutput, QuantileTransformer};
mod power;
pub use power::{PowerMap, PowerMethod, PowerTransformer};
mod bins;
pub use bins::{BinMap, BinStrategy, KBinsDiscretizer, QuantileMethod};
mod splines;
pub use splines::{SplineExtrapolation, SplineKnots, SplineMap, SplineTransformer};
mod labels;
pub use labels::{LabelBinarizer, LabelEncoder, MultiLabelBinarizer};
mod categorical;
pub use categorical::{DropCategory, OneHotEncoder, OrdinalEncoder};
mod polynomial;
pub use polynomial::{PolynomialFeatures, PolynomialMap};
mod function;
pub use function::{FittedFunction, FunctionTransformer};

#[cfg(feature = "full")]
pub use ferrolearn_preprocess as backend;
#[cfg(feature = "full")]
pub use ferrolearn_preprocess::TargetEncoder;

#[derive(Clone, Copy)]
pub enum Norm {
    L1,
    L2,
    Max,
}

/// Unit-length rows. The all-zero vector is left unchanged.
pub struct Normalizer(pub Norm);
impl Normalizer {
    pub fn transform(&self, x: &Matrix) -> Result<Matrix> {
        let mut out = x.clone();
        self.transform_inplace(&mut out)?;
        Ok(out)
    }

    pub fn transform_inplace(&self, x: &mut Matrix) -> Result<()> {
        check(x, x.ncols())?;
        x.axis_iter_mut(Axis(0))
            .into_par_iter()
            .with_min_len(256)
            .for_each(|mut row| {
                let largest = row.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
                if largest == 0. {
                    return;
                }
                // Normalize in two stages so squaring extreme magnitudes stays finite.
                row /= largest;
                let norm = match self.0 {
                    Norm::L1 => row.iter().map(|v| v.abs()).sum(),
                    Norm::L2 => row.dot(&row).sqrt(),
                    Norm::Max => return,
                };
                row /= norm;
            });
        Ok(())
    }
}

/// A value exactly at the threshold maps to zero.
pub struct Binarizer(pub f64);
impl Binarizer {
    pub fn transform(&self, x: &Matrix) -> Result<Matrix> {
        let mut out = x.clone();
        self.transform_inplace(&mut out)?;
        Ok(out)
    }

    pub fn transform_inplace(&self, x: &mut Matrix) -> Result<()> {
        check(x, x.ncols())?;
        if !self.0.is_finite() {
            return Err("threshold must be finite");
        }
        x.mapv_inplace(|v| f64::from(v > self.0));
        Ok(())
    }
}

/// Linear interpolation between neighboring order statistics.
pub(crate) fn quantile(sorted: &[f64], q: f64) -> f64 {
    let rank = (sorted.len() - 1) as f64 * q;
    let t = rank.fract();
    sorted[rank.floor() as usize] * (1. - t) + sorted[rank.ceil() as usize] * t
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct StandardScaler {
    count: usize,
    mean: Vector,
    m2: Vector,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for StandardScaler {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        struct State {
            count: usize,
            mean: Vector,
            m2: Vector,
        }
        let State { count, mean, m2 } = State::deserialize(deserializer)?;
        if count == 0
            || mean.is_empty()
            || mean.len() != m2.len()
            || mean.iter().any(|v| !v.is_finite())
            || m2.iter().any(|&v| !v.is_finite() || v < 0.)
        {
            return Err(serde::de::Error::custom("invalid feature moments"));
        }
        Ok(Self { count, mean, m2 })
    }
}

/// Center a train Gram matrix or a test-by-train cross kernel in feature space.
pub struct KernelCenterer {
    column_mean: Vector,
}

impl KernelCenterer {
    pub fn column_mean(&self) -> &Vector {
        &self.column_mean
    }
    pub fn fit(k: &Matrix) -> Result<Self> {
        check(k, k.nrows())?;
        Ok(Self {
            column_mean: k.mean_axis(Axis(0)).unwrap(),
        })
    }
    pub fn transform(&self, k: &Matrix) -> Result<Matrix> {
        let mut centered = k.clone();
        self.transform_in_place(&mut centered)?;
        Ok(centered)
    }
    pub fn transform_in_place(&self, k: &mut Matrix) -> Result<()> {
        check(k, self.column_mean.len())?;
        let mean = self.column_mean.mean().unwrap();
        for mut row in k.rows_mut() {
            let offset = row.mean().unwrap() - mean;
            row -= &self.column_mean;
            row -= offset;
        }
        Ok(())
    }
}

impl StandardScaler {
    pub fn fit(x: &Matrix) -> Result<Self> {
        check(x, x.ncols())?;
        let rows = (65536 / x.ncols()).max(1);
        let parts: Vec<_> = x
            .axis_chunks_iter(Axis(0), rows)
            .into_par_iter()
            .map(|chunk| {
                let mean = chunk.mean_axis(Axis(0)).unwrap();
                let mut m2 = Vector::zeros(chunk.ncols());
                for row in chunk.rows() {
                    ndarray::Zip::from(&mut m2)
                        .and(row)
                        .and(&mean)
                        .for_each(|sum, &v, &m| *sum += (v - m).powi(2));
                }
                Self {
                    count: chunk.nrows(),
                    mean,
                    m2,
                }
            })
            .collect();
        let mut parts = parts.into_iter();
        let mut stats = parts.next().unwrap();
        for part in parts {
            stats.merge(&part)?;
        }
        Ok(stats)
    }

    pub fn merge(&mut self, other: &Self) -> Result<()> {
        if self.mean.len() != other.mean.len() {
            return Err("cannot merge different feature counts");
        }
        let n = self
            .count
            .checked_add(other.count)
            .ok_or("sample count overflow")?;
        let fraction = other.count as f64 / n as f64;
        let delta = &other.mean - &self.mean;
        self.m2 += &other.m2;
        self.m2
            .scaled_add(self.count as f64 * fraction, &(&delta * &delta));
        self.mean.scaled_add(fraction, &delta);
        self.count = n;
        Ok(())
    }

    pub fn partial_fit(&mut self, x: &Matrix) -> Result<()> {
        self.merge(&Self::fit(x)?)
    }

    pub fn mean(&self) -> &Vector {
        &self.mean
    }

    pub fn variance(&self) -> Vector {
        &self.m2 / self.count as f64
    }

    pub fn count(&self) -> usize {
        self.count
    }

    pub fn scale(&self) -> Vector {
        self.m2.mapv(|v| {
            if v == 0.0 {
                1.0
            } else {
                (v / self.count as f64).sqrt()
            }
        })
    }

    pub fn transform(&self, x: &Matrix) -> Result<Matrix> {
        let mut out = x.clone();
        self.transform_inplace(&mut out)?;
        Ok(out)
    }

    pub fn transform_inplace(&self, x: &mut Matrix) -> Result<()> {
        check(x, self.mean.len())?;
        let scale = self.scale();
        x.axis_chunks_iter_mut(Axis(0), 1024)
            .into_par_iter()
            .for_each(|mut chunk| {
                chunk -= &self.mean;
                chunk /= &scale;
            });
        Ok(())
    }
}
