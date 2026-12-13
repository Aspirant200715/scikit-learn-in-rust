use crate::{Matrix, Result};
#[cfg(feature = "full")]
pub use ferrolearn_preprocess::{ImputeStrategy, IterativeImputer, KNNImputer, SimpleImputer};

/// Track columns with NaNs in the training set. Reject new missing columns.
pub struct MissingIndicator {
    width: usize,
    columns: Vec<usize>,
}

impl MissingIndicator {
    pub fn fit(x: &Matrix) -> Result<Self> {
        if x.is_empty() || x.iter().any(|v| v.is_infinite()) {
            return Err("invalid imputer input");
        }
        let columns = (0..x.ncols())
            .filter(|&j| x.column(j).iter().any(|v| v.is_nan()))
            .collect();
        Ok(Self {
            width: x.ncols(),
            columns,
        })
    }
    pub fn transform(&self, x: &Matrix) -> Result<Matrix> {
        if x.ncols() != self.width
            || Self::fit(x)?
                .columns
                .iter()
                .any(|j| self.columns.binary_search(j).is_err())
        {
            return Err("unexpected columns or new missing values");
        }
        Ok(Matrix::from_shape_fn(
            (x.nrows(), self.columns.len()),
            |(i, j)| f64::from(x[[i, self.columns[j]]].is_nan()),
        ))
    }
}
