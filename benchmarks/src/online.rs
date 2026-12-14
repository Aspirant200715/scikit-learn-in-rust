//! A single ordered SGD pass, shared by the stream experiments and reference tests.
use anyhow::{Error, Result, ensure};
use rand::{Rng, SeedableRng, rngs::StdRng};
use sklearn_rust::{
    Matrix, Vector, array,
    linear_model::{SGDRegressor, SgdOptions, SgdPenalty, SgdRate, SgdRegressorFit},
};

pub mod sparse;

pub const RATE: f64 = 0.05;
pub const SEED: u64 = 42;
pub const SHIFT: usize = 1024;
pub const WARMUP: usize = SHIFT / 2;

/// A fixed input distribution with a changing conditional mean. Flipping
/// the first coefficient, rather than changing X, isolates concept drift.
pub struct Signal {
    rng: StdRng,
    row: usize,
}

impl Default for Signal {
    fn default() -> Self {
        Self::with_seed(SEED)
    }
}

impl Signal {
    pub fn with_seed(seed: u64) -> Self {
        Self {
            rng: StdRng::seed_from_u64(seed),
            row: 0,
        }
    }

    /// Draw a row without building estimator inputs, e.g. for scalar replay.
    pub fn draw(&mut self) -> ([f64; 2], f64) {
        let sign = if (self.row / SHIFT).is_multiple_of(2) {
            1.
        } else {
            -1.
        };
        self.row += 1;
        let u = self.rng.random_range(-1.0..1.);
        let v = self.rng.random_range(-1.0..1.);
        let noise = self.rng.random_range(-0.02..0.02);
        ([u, v], 0.25 + sign * 2. * u - 0.5 * v + noise)
    }

    pub fn sample(&mut self) -> (Matrix, Vector) {
        let ([u, v], y) = self.draw();
        (array![[u, v]], array![y])
    }
}

/// The snapshot is an independent copy taken after exactly `warmup` labels.
/// Prediction never changes the model or advances its learning clock.
pub struct Learner {
    online: Option<SgdRegressorFit>,
    frozen: Option<SgdRegressorFit>,
    rate: f64,
}

impl Default for Learner {
    fn default() -> Self {
        Self::with_rate(RATE)
    }
}

impl Learner {
    pub fn with_rate(rate: f64) -> Self {
        Self {
            online: None,
            frozen: None,
            rate,
        }
    }

    pub fn updates(&self) -> usize {
        self.online
            .as_ref()
            .map_or(0, SgdRegressorFit::samples_seen)
    }

    pub fn predict(&self, x: &Matrix) -> Result<f64> {
        self.online.as_ref().map_or(Ok(0.), |fit| predict(fit, x))
    }

    pub fn frozen(&self, x: &Matrix) -> Result<Option<f64>> {
        self.frozen.as_ref().map(|fit| predict(fit, x)).transpose()
    }

    pub fn learn(&mut self, x: &Matrix, y: &Vector, warmup: usize) -> Result<()> {
        ensure!(x.nrows() == 1, "expected a single online example");
        if let Some(model) = &mut self.online {
            model.partial_fit(x, y, None).map_err(Error::msg)?;
        } else {
            self.online = Some(
                regressor(self.rate)
                    .partial_fit(x, y, None)
                    .map_err(Error::msg)?,
            );
        }
        if self.updates() == warmup {
            self.frozen = self.online.clone();
        }
        Ok(())
    }
}

pub fn regressor(rate: f64) -> SGDRegressor {
    SGDRegressor {
        options: SgdOptions {
            shuffle: false,
            penalty: SgdPenalty::None,
            alpha: 0.,
            learning_rate: SgdRate::Constant(rate),
            tol: None,
            ..Default::default()
        },
        ..Default::default()
    }
}

fn predict(model: &SgdRegressorFit, x: &Matrix) -> Result<f64> {
    ensure!(x.nrows() == 1, "expected one row for a prediction");
    model.predict_one(x.row(0)).map_err(Error::msg)
}
