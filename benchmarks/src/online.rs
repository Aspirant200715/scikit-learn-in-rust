//! A single ordered SGD pass, shared by the stream experiments and reference tests.
use anyhow::{Error, Result, ensure};
use sklearn_rust::{
    Matrix, Vector,
    linear_model::{SGDRegressor, SgdOptions, SgdPenalty, SgdRate, SgdRegressorFit},
};

pub const RATE: f64 = 0.05;

/// The snapshot is an independent copy taken after exactly `warmup` labels.
/// Prediction never changes the model or advances its learning clock.
#[derive(Default)]
pub struct Learner {
    online: Option<SgdRegressorFit>,
    frozen: Option<SgdRegressorFit>,
}

impl Learner {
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
            let config = SGDRegressor {
                options: SgdOptions {
                    shuffle: false,
                    penalty: SgdPenalty::None,
                    alpha: 0.,
                    learning_rate: SgdRate::Constant(RATE),
                    tol: None,
                    ..Default::default()
                },
                ..Default::default()
            };
            self.online = Some(config.partial_fit(x, y, None).map_err(Error::msg)?);
        }
        if self.updates() == warmup {
            self.frozen = self.online.clone();
        }
        Ok(())
    }
}

fn predict(model: &SgdRegressorFit, x: &Matrix) -> Result<f64> {
    ensure!(x.nrows() == 1, "expected one row for a prediction");
    Ok(model.predict(x).map_err(Error::msg)?[0])
}
