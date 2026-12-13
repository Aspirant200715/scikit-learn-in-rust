//! Generate monomials by degree then lexicographic order. A CSR expansion
//! enumerates only products of stored nonzeros, computing the corresponding
//! full feature IDs combinatorially instead of materializing a powers table.
use crate::{
    Array2, Axis, Matrix, Result, check,
    csr::{CsrMatrix, Features},
};
use rayon::prelude::*;

#[derive(Clone, Copy, Debug)]
pub struct PolynomialFeatures {
    pub degree: usize,
    pub min_degree: usize,
    pub interaction_only: bool,
    pub include_bias: bool,
}

impl Default for PolynomialFeatures {
    fn default() -> Self {
        Self {
            degree: 2,
            min_degree: 0,
            interaction_only: false,
            include_bias: true,
        }
    }
}

/// The fitted plan stores one column range per degree, not per monomial.
pub struct PolynomialMap {
    width: usize,
    output: usize,
    bias: bool,
    distinct: bool,
    groups: Vec<Group>,
}

struct Group {
    degree: usize,
    offset: usize,
    count: usize,
    universe: usize,
}

fn choose(n: usize, k: usize) -> Option<usize> {
    if k > n {
        return Some(0);
    }
    let mut value = 1usize;
    for i in 1..=k.min(n - k) {
        value = usize::try_from(value as u128 * (n - i + 1) as u128 / i as u128).ok()?;
    }
    Some(value)
}

// Visits combinations with replacement unless distinct columns are required.
fn terms(n: usize, d: usize, distinct: bool, ids: &mut Vec<usize>, mut emit: impl FnMut(&[usize])) {
    if n == 0 || (distinct && d > n) {
        return;
    }
    let step = usize::from(distinct);
    ids.clear();
    ids.extend((0..d).map(|i| i * step));
    loop {
        emit(ids);
        let Some(i) = (0..d).rev().find(|&i| ids[i] < n - 1 - (d - 1 - i) * step) else {
            return;
        };
        ids[i] += 1;
        for j in i + 1..d {
            ids[j] = ids[j - 1] + step;
        }
    }
}

impl PolynomialFeatures {
    pub fn new(degree: usize) -> Self {
        Self {
            degree,
            ..Self::default()
        }
    }
    pub fn fit<'a>(&self, x: impl Into<Features<'a>>) -> Result<PolynomialMap> {
        let x = x.into();
        x.validate(|_| true)?;
        let width = x.shape().1;
        let mut output = usize::from(self.include_bias);
        let mut groups = vec![];
        if self.min_degree > self.degree {
            return Err("minimum degree exceeds maximum");
        }
        let max = if self.interaction_only {
            width.min(self.degree)
        } else {
            self.degree
        };
        let overflow = "polynomial feature count overflow";
        if max > (isize::MAX as usize) / size_of::<usize>() {
            return Err("degree too large to enumerate");
        }
        for degree in self.min_degree.max(1)..=max {
            // Repeated choices i_0 <= ... <= i_d map to strictly increasing
            // choices i_0, i_1+1, ... in a larger universe.
            let universe = if self.interaction_only {
                width
            } else {
                width.checked_add(degree - 1).ok_or(overflow)?
            };
            let count = choose(universe, degree).ok_or(overflow)?;
            groups.push(Group {
                degree,
                offset: output,
                count,
                universe,
            });
            output = output.checked_add(count).ok_or(overflow)?;
        }
        if output == 0 || output > isize::MAX as usize {
            return Err("empty or oversized polynomial expansion");
        }
        Ok(PolynomialMap {
            width,
            output,
            bias: self.include_bias,
            distinct: self.interaction_only,
            groups,
        })
    }
}

fn zeros<T: Copy + Default>(rows: usize, cols: usize) -> Result<Array2<T>> {
    let err = "polynomial expansion too large to store densely";
    let n = rows.checked_mul(cols).ok_or(err)?;
    let mut values = Vec::new();
    values.try_reserve_exact(n).map_err(|_| err)?;
    values.resize(n, T::default());
    Array2::from_shape_vec((rows, cols), values).map_err(|_| err)
}

impl PolynomialMap {
    pub fn n_features_out(&self) -> usize {
        self.output
    }

    /// One row per monomial and one column per input feature. Only request
    /// this dense table for expansions small enough to fit in memory.
    pub fn powers(&self) -> Result<Array2<usize>> {
        let mut powers = zeros(self.output, self.width)?;
        let mut scratch = Vec::new();
        for g in &self.groups {
            let mut j = g.offset;
            terms(self.width, g.degree, self.distinct, &mut scratch, |ids| {
                for &i in ids {
                    powers[[j, i]] += 1;
                }
                j += 1;
            });
        }
        Ok(powers)
    }

    pub fn transform(&self, x: &Matrix) -> Result<Matrix> {
        check(x, self.width)?;
        let mut out: Matrix = zeros(x.nrows(), self.output)?;
        out.axis_chunks_iter_mut(Axis(0), 128)
            .into_par_iter()
            .enumerate()
            .for_each(|(block, mut z)| {
                let start = block * 128;
                let mut scratch = Vec::new();
                if self.bias {
                    z.column_mut(0).fill(1.);
                }
                for g in &self.groups {
                    let mut j = g.offset;
                    terms(self.width, g.degree, self.distinct, &mut scratch, |ids| {
                        for (i, v) in z.column_mut(j).iter_mut().enumerate() {
                            *v = ids.iter().map(|&k| x[[i + start, k]]).product();
                        }
                        j += 1;
                    });
                }
            });
        check(&out, self.output)?;
        Ok(out)
    }

    pub fn transform_sparse(&self, x: &CsrMatrix) -> Result<CsrMatrix> {
        if x.shape().1 != self.width {
            return Err("feature count mismatch");
        }
        let (mut offsets, mut columns, mut values) = (vec![0], vec![], vec![]);
        let mut row = Vec::new();
        let mut scratch = Vec::new();
        for i in 0..x.shape().0 {
            row.clear();
            row.extend(x.row(i).filter(|&(_, v)| v != 0.));
            if self.bias {
                columns.push(0);
                values.push(1.);
            }
            for g in &self.groups {
                terms(row.len(), g.degree, self.distinct, &mut scratch, |ids| {
                    // Count lexicographically later combinations by the first
                    // position at which they exceed this tuple (hockey stick).
                    let mut rank = g.count - 1;
                    let mut value = 1.;
                    for (pos, &k) in ids.iter().enumerate() {
                        let (col, v) = row[k];
                        let picked = col + if self.distinct { 0 } else { pos };
                        rank -= choose(g.universe - 1 - picked, g.degree - pos).unwrap();
                        value *= v;
                    }
                    if value != 0. {
                        columns.push(g.offset + rank);
                        values.push(value);
                    }
                });
            }
            offsets.push(columns.len());
        }
        CsrMatrix::new((x.shape().0, self.output), offsets, columns, values)
    }
}
