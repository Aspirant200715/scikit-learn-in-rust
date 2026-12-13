//! Explicit feature maps for histogram and polynomial kernels.
use crate::{Axis, Matrix, Result, check};
use rand::{Rng, SeedableRng, rngs::StdRng};
use rustfft::{FftPlanner, num_complex::Complex};
use std::f64::consts::{PI, TAU};

#[cfg(feature = "full")]
pub use ferrolearn_kernel::{Nystroem, RBFSampler};

pub struct AdditiveChi2Sampler {
    pub steps: usize,
    pub interval: f64,
}
impl AdditiveChi2Sampler {
    pub fn transform(&self, x: &Matrix) -> Result<Matrix> {
        check(x, x.ncols())?;
        let t = self.interval;
        if self.steps == 0 || !t.is_finite() || t <= 0. || x.iter().any(|&v| v < 0.) {
            return Err("require nonnegative input, positive steps and interval");
        }
        let width = self
            .steps
            .checked_mul(2)
            .and_then(|s| (s - 1).checked_mul(x.ncols()))
            .ok_or("too many features")?;
        Ok(Matrix::from_shape_fn((x.nrows(), width), |(i, j)| {
            let band = j / x.ncols();
            let v = x[[i, j % x.ncols()]];
            if band == 0 || v == 0. {
                return (v * t).sqrt();
            }
            let freq = t * band.div_ceil(2) as f64;
            let arg = freq * v.ln();
            (2. * t * v / (PI * freq).cosh()).sqrt()
                * if band % 2 == 1 { arg.cos() } else { arg.sin() }
        }))
    }
}

pub struct SkewedChi2Sampler {
    pub skew: f64,
    pub components: usize,
    pub seed: u64,
}
impl SkewedChi2Sampler {
    pub fn transform(&self, x: &Matrix) -> Result<Matrix> {
        check(x, x.ncols())?;
        if !self.skew.is_finite() || self.components == 0 || x.iter().any(|v| *v <= -self.skew) {
            return Err("require x + skew > 0 and positive component count");
        }
        let mut rng = StdRng::seed_from_u64(self.seed);
        let w = Matrix::from_shape_fn((x.ncols(), self.components), |_| {
            let u: f64 = rng.sample(rand::distr::Open01);
            (u * PI / 2.).tan().ln() / PI
        });
        let b = crate::Vector::from_shape_fn(self.components, |_| rng.random::<f64>() * TAU);
        Ok((x.mapv(|v| (v + self.skew).ln()).dot(&w) + b)
            .mapv(|v| (2. / self.components as f64).sqrt() * v.cos()))
    }
}

/// TensorSketch for (gamma * x·y + coef0)^degree, via circular convolution.
pub struct PolynomialCountSketch {
    pub degree: usize,
    pub gamma: f64,
    pub coef0: f64,
    pub components: usize,
    pub seed: u64,
}

impl PolynomialCountSketch {
    pub fn transform(&self, x: &Matrix) -> Result<Matrix> {
        check(x, x.ncols())?;
        let m = self.components;
        if self.degree == 0
            || m == 0
            || !self.gamma.is_finite()
            || self.gamma < 0.
            || !self.coef0.is_finite()
            || self.coef0 < 0.
        {
            return Err("invalid polynomial sketch parameters");
        }
        let mut rng = StdRng::seed_from_u64(self.seed);
        let hashes: Vec<Vec<_>> = (0..self.degree)
            .map(|_| {
                (0..=x.ncols())
                    .map(|_| {
                        (
                            rng.random_range(0..m),
                            if rng.random::<bool>() { 1. } else { -1. },
                        )
                    })
                    .collect()
            })
            .collect();
        let mut planner = FftPlanner::new();
        let fft = planner.plan_fft_forward(m);
        let inv = planner.plan_fft_inverse(m);
        let mut output = Matrix::zeros((x.nrows(), m));
        let mut tmp = vec![Complex::<f64>::default(); m];
        let mut product = tmp.clone();
        for (row, mut out) in x.rows().into_iter().zip(output.axis_iter_mut(Axis(0))) {
            product.fill(Complex::new(1., 0.));
            for h in &hashes {
                tmp.fill(Complex::default());
                for (v, &(j, s)) in row
                    .iter()
                    .map(|v| v * self.gamma.sqrt())
                    .chain([self.coef0.sqrt()])
                    .zip(h)
                {
                    tmp[j].re += s * v;
                }
                fft.process(&mut tmp);
                for (p, t) in product.iter_mut().zip(&tmp) {
                    *p *= t;
                }
            }
            inv.process(&mut product);
            for (v, p) in out.iter_mut().zip(&product) {
                *v = p.re / m as f64;
            }
        }
        Ok(output)
    }
}
