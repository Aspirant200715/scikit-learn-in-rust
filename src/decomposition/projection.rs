use crate::{Axis, Matrix, Result, Vector, check};
use nalgebra::DMatrix;

/// Dense principal component analysis using a full, centered SVD.
///
/// ```
/// use sklearn_rust::{array, decomposition::PCA};
/// let x = array![[1., 2.], [2., 4.], [3., 6.]];
/// let fit = PCA::new(1).fit_matrix(&x)?;
/// let z = fit.transform(&x)?;
/// assert!((fit.inverse_transform(&z)? - x).mapv(f64::abs).sum() < 1e-10);
/// # Ok::<_, sklearn_rust::Error>(())
/// ```
#[derive(Clone, Copy, Default)]
pub struct PCA {
    rank: Rank,
    whiten: bool,
}

#[derive(Clone, Copy, Default)]
enum Rank {
    #[default]
    All,
    Count(usize),
    Fraction(f64),
}

/// A fitted orthogonal projection. Rows of `components()` are unit axes.
pub struct Projection {
    components: Matrix,
    mean: Vector,
    singular_values: Vector,
    explained_variance: Vector,
    explained_variance_ratio: Vector,
    noise_variance: f64,
    whiten: bool,
}

// Request right vectors only. No n_samples × n_samples covariance matrix.
fn decompose(a: DMatrix<f64>) -> Result<(Vector, DMatrix<f64>)> {
    if a.iter().any(|v| !v.is_finite()) {
        return Err("non-finite SVD input; rescale features");
    }
    let svd = a
        .try_svd(false, true, 5. * f64::EPSILON, 10_000)
        .ok_or("SVD failed to converge")?;
    let s = Vector::from_iter(svd.singular_values.iter().copied());
    let vt = svd.v_t.ok_or("missing right singular vectors")?;
    if s.iter().chain(vt.iter()).any(|v| !v.is_finite()) {
        return Err("SVD overflow; rescale features");
    }
    Ok((s, vt))
}

fn axes(vt: &DMatrix<f64>, k: usize) -> Matrix {
    let mut axes = Matrix::from_shape_fn((k, vt.ncols()), |(i, j)| vt[(i, j)]);
    // Resolve sign ambiguity by making the first largest-magnitude loading positive.
    for mut row in axes.rows_mut() {
        let pivot = row
            .iter()
            .copied()
            .fold(0_f64, |a, b| if b.abs() > a.abs() { b } else { a });
        if pivot < 0. {
            row *= -1.;
        }
    }
    axes
}

impl PCA {
    pub fn new(n_components: usize) -> Self {
        Self {
            rank: Rank::Count(n_components),
            whiten: false,
        }
    }
    pub fn auto() -> Self {
        Self::default()
    }
    /// Keep the fewest components whose cumulative ratio exceeds `fraction`.
    pub fn with_variance_ratio(fraction: f64) -> Self {
        Self {
            rank: Rank::Fraction(fraction),
            whiten: false,
        }
    }
    pub fn with_whiten(mut self, whiten: bool) -> Self {
        self.whiten = whiten;
        self
    }

    /// Accept a unit target for compatibility with the full catalog's unsupervised interface.
    pub fn fit(&self, x: &Matrix, _: &()) -> Result<Projection> {
        self.fit_matrix(x)
    }

    pub fn fit_matrix(&self, x: &Matrix) -> Result<Projection> {
        let (n, p) = x.dim();
        check(x, p)?;
        if n < 2 {
            return Err("PCA needs at least two samples");
        }
        let limit = n.min(p);
        match self.rank {
            Rank::Count(k) if k == 0 || k > limit => {
                return Err("invalid principal component count");
            }
            Rank::Fraction(q) if !(q > 0. && q < 1.) => {
                return Err("variance fraction must be between zero and one");
            }
            _ => {}
        }
        let mean = x.mean_axis(Axis(0)).unwrap();
        let a = DMatrix::from_fn(n, p, |i, j| x[[i, j]] - mean[j]);
        let (s, vt) = decompose(a)?;
        let variance = s.mapv(|v| (v / ((n - 1) as f64).sqrt()).powi(2));
        let total = variance.sum();
        if !total.is_finite() {
            return Err("variance overflow; rescale features");
        }
        let k = match self.rank {
            Rank::Count(k) => k,
            Rank::All => limit,
            Rank::Fraction(q) => {
                if total == 0. {
                    return Err("cannot select a variance fraction on constant data");
                }
                let mut sum = 0.;
                variance
                    .iter()
                    .position(|v| {
                        sum += v;
                        sum > q * total
                    })
                    .map_or(limit, |i| i + 1)
            }
        };
        let noise_variance = if k < limit {
            variance.iter().skip(k).sum::<f64>() / (limit - k) as f64
        } else {
            0.
        };
        let explained_variance = Vector::from_iter(variance.iter().take(k).copied());
        Ok(Projection {
            components: axes(&vt, k),
            mean,
            singular_values: Vector::from_iter(s.iter().take(k).copied()),
            explained_variance_ratio: &explained_variance / total,
            explained_variance,
            noise_variance,
            whiten: self.whiten,
        })
    }
}

impl Projection {
    pub fn components(&self) -> &Matrix {
        &self.components
    }
    pub fn mean(&self) -> &Vector {
        &self.mean
    }
    pub fn singular_values(&self) -> &Vector {
        &self.singular_values
    }
    pub fn explained_variance(&self) -> &Vector {
        &self.explained_variance
    }
    /// Undefined (NaN) for a training set with zero total variance.
    pub fn explained_variance_ratio(&self) -> &Vector {
        &self.explained_variance_ratio
    }
    pub fn noise_variance(&self) -> f64 {
        self.noise_variance
    }

    pub fn transform(&self, x: &Matrix) -> Result<Matrix> {
        check(x, self.components.ncols())?;
        let mut z = (x - &self.mean).dot(&self.components.t());
        if self.whiten {
            z /= &self.explained_variance.mapv(|v| v.sqrt().max(f64::EPSILON));
        }
        Ok(z)
    }
    pub fn inverse_transform(&self, z: &Matrix) -> Result<Matrix> {
        check(z, self.components.nrows())?;
        let mut x = if self.whiten {
            (z * &self.explained_variance.mapv(f64::sqrt)).dot(&self.components)
        } else {
            z.dot(&self.components)
        };
        x += &self.mean;
        Ok(x)
    }
}
