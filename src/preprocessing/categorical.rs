use super::{LabelEncoder, labels::indicators};
use crate::{
    Array2, Matrix, Result,
    csr::{CsrMatrix, Features},
};

/// Independent, sorted vocabularies, one per input column.
pub struct OrdinalEncoder<T> {
    columns: Vec<LabelEncoder<T>>,
    unknown: Option<f64>,
}

impl<T: PartialOrd + Clone> OrdinalEncoder<T> {
    pub fn fit(x: &Array2<T>) -> Result<Self> {
        if x.is_empty() {
            return Err("expected nonempty categorical data");
        }
        let columns = x
            .columns()
            .into_iter()
            .map(|c| LabelEncoder::learn(c.iter()))
            .collect::<Result<_>>()?;
        Ok(Self {
            columns,
            unknown: None,
        })
    }
    pub fn categories(&self) -> impl Iterator<Item = &[T]> {
        self.columns.iter().map(LabelEncoder::classes)
    }
    /// By default new categories are errors. To represent them, reserve
    /// a distinct integer (or NaN) that cannot denote a learned category.
    pub fn with_unknown_value(mut self, value: f64) -> Result<Self> {
        if !value.is_nan()
            && (value.fract() != 0.
                || self
                    .categories()
                    .any(|v| (0.0..v.len() as f64).contains(&value)))
        {
            return Err("unknown code must be NaN or an unused integer");
        }
        self.unknown = Some(value);
        Ok(self)
    }
    fn check<U>(&self, x: &Array2<U>) -> Result<()> {
        if x.nrows() == 0 || x.ncols() != self.columns.len() {
            return Err("expected matching categorical feature count");
        }
        Ok(())
    }
    pub fn transform(&self, x: &Array2<T>) -> Result<Matrix> {
        self.check(x)?;
        let mut out = Matrix::zeros(x.dim());
        for ((i, j), value) in x.indexed_iter() {
            out[[i, j]] = self.columns[j]
                .lookup(value)?
                .map(|k| k as f64)
                .or(self.unknown)
                .ok_or("unknown category")?;
        }
        Ok(out)
    }
    pub fn inverse_transform(&self, z: &Matrix) -> Result<Array2<Option<T>>> {
        self.check(z)?;
        let mut out = Array2::from_elem(z.dim(), None);
        for ((i, j), &v) in z.indexed_iter() {
            if self
                .unknown
                .is_some_and(|u| v == u || (v.is_nan() && u.is_nan()))
            {
                continue;
            }
            if v.fract() != 0. || v < 0. {
                return Err("invalid ordinal code");
            }
            out[[i, j]] = Some(
                self.columns[j]
                    .classes()
                    .get(v as usize)
                    .ok_or("invalid ordinal code")?
                    .clone(),
            );
        }
        Ok(out)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DropCategory {
    None,
    First,
    IfBinary,
}

/// Disjoint indicator blocks, one for each input feature. CSR storage
/// needs at most one nonzero per original field, regardless of cardinality.
pub struct OneHotEncoder<T> {
    ordinal: OrdinalEncoder<T>,
    offsets: Vec<usize>,
    ignore_unknown: bool,
}

impl<T: PartialOrd + Clone> OneHotEncoder<T> {
    pub fn fit(x: &Array2<T>) -> Result<Self> {
        Self::fit_with_options(x, DropCategory::None, false)
    }
    pub fn fit_with_options(
        x: &Array2<T>,
        drop: DropCategory,
        ignore_unknown: bool,
    ) -> Result<Self> {
        let ordinal = OrdinalEncoder::fit(x)?;
        let mut offsets = vec![0];
        for categories in ordinal.categories() {
            let skip = drop == DropCategory::First
                || (drop == DropCategory::IfBinary && categories.len() == 2);
            offsets.push(offsets.last().unwrap() + categories.len() - usize::from(skip));
        }
        Ok(Self {
            ordinal,
            offsets,
            ignore_unknown,
        })
    }
    pub fn categories(&self) -> impl Iterator<Item = &[T]> {
        self.ordinal.categories()
    }
    pub fn n_features_out(&self) -> usize {
        *self.offsets.last().unwrap()
    }
    fn skip(&self, j: usize) -> usize {
        self.ordinal.columns[j].classes().len() - (self.offsets[j + 1] - self.offsets[j])
    }
    fn encode(&self, row: ndarray::ArrayView1<'_, T>, mut hit: impl FnMut(usize)) -> Result<()> {
        for (j, value) in row.iter().enumerate() {
            match self.ordinal.columns[j].lookup(value)? {
                Some(k) if k >= self.skip(j) => hit(self.offsets[j] + k - self.skip(j)),
                None if !self.ignore_unknown => return Err("unknown category"),
                _ => (),
            }
        }
        Ok(())
    }
    pub fn transform_sparse(&self, x: &Array2<T>) -> Result<CsrMatrix> {
        self.ordinal.check(x)?;
        indicators(x.nrows(), self.n_features_out(), 1., |i, columns| {
            self.encode(x.row(i), |j| columns.push(j))
        })
    }
    pub fn transform(&self, x: &Array2<T>) -> Result<Matrix> {
        self.ordinal.check(x)?;
        let mut out = Matrix::zeros((x.nrows(), self.n_features_out()));
        for (i, row) in x.rows().into_iter().enumerate() {
            self.encode(row, |j| out[[i, j]] = 1.)?;
        }
        Ok(out)
    }
    /// An all-zero block denotes the dropped category, or an unknown value
    /// when no category was dropped and `ignore_unknown` is enabled.
    pub fn inverse_transform<'a>(&self, z: impl Into<Features<'a>>) -> Result<Array2<Option<T>>> {
        let z = z.into();
        let (n, width) = z.shape();
        if n == 0 || width != self.n_features_out() {
            return Err("one-hot feature count mismatch");
        }
        let mut decoded = Array2::from_elem((n, self.ordinal.columns.len()), None);
        for (i, mut row) in decoded.rows_mut().into_iter().enumerate() {
            let mut j = 0;
            let mut invalid = false;
            z.visit(i, |col, v| {
                if v == 0. {
                    return;
                }
                while self.offsets[j + 1] <= col {
                    j += 1;
                }
                invalid |= v != 1. || row[j].is_some();
                let id = col - self.offsets[j] + self.skip(j);
                row[j] = Some(self.ordinal.columns[j].classes()[id].clone());
            });
            if invalid {
                return Err("expected at most one active indicator per feature");
            }
            for (j, slot) in row.iter_mut().enumerate().filter(|(_, v)| v.is_none()) {
                if self.skip(j) == 1 {
                    *slot = Some(self.ordinal.columns[j].classes()[0].clone());
                } else if !self.ignore_unknown {
                    return Err("empty indicator block");
                }
            }
        }
        Ok(decoded)
    }
}
