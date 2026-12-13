//! Population standardization with parallel batch reduction.
use crate::{Axis, Matrix, Result, Vector, check};
use rayon::prelude::*;

mod scaling;
pub use scaling::{MaxAbsScaler, MinMaxScaler, RobustScaler};

#[cfg(feature = "full")]
pub use ferrolearn_preprocess as backend;
#[cfg(feature = "full")]
pub use ferrolearn_preprocess::{
    Binarizer, FunctionTransformer, KBinsDiscretizer, LabelBinarizer, LabelEncoder,
    MultiLabelBinarizer, Normalizer, OneHotEncoder, OrdinalEncoder, PolynomialFeatures,
    PowerTransformer, QuantileTransformer, SplineTransformer, TargetEncoder,
};

/// Linear interpolation between neighboring order statistics.
pub(crate) fn quantile(sorted: &[f64], q: f64) -> f64 {
    let rank = (sorted.len() - 1) as f64 * q;
    let t = rank.fract();
    sorted[rank.floor() as usize] * (1. - t) + sorted[rank.ceil() as usize] * t
}

#[derive(Clone, Debug)]
pub struct StandardScaler {
    count: usize,
    mean: Vector,
    m2: Vector,
}

/// Center a train Gram matrix or a test-by-train cross kernel in feature space.
pub struct KernelCenterer {
    column_mean: Vector,
}

impl KernelCenterer {
    pub fn fit(k: &Matrix) -> Result<Self> {
        check(k, k.nrows())?;
        Ok(Self {
            column_mean: k.mean_axis(Axis(0)).unwrap(),
        })
    }
    pub fn transform(&self, k: &Matrix) -> Result<Matrix> {
        check(k, self.column_mean.len())?;
        Ok(
            k - &self.column_mean - &k.mean_axis(Axis(1)).unwrap().insert_axis(Axis(1))
                + self.column_mean.mean().unwrap(),
        )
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
